"""Data, model wrapper, PGD evaluation and checkpoint helpers.

Images stay in [0, 1] everywhere (data loaders, attacks, CURE's finite differences). The
per-channel normalization lives inside the model (`Normalize`), so an l_inf budget of 8/255 and
the clipping to valid images are exact. The original repo normalized in the loader and attacked
in normalized space, approximating 1/std by 5.
"""
import glob
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.datasets as datasets
import torchvision.transforms as transforms
from torch.utils.data import DataLoader

from utils.resnet import ResNet18

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2023, 0.1994, 0.2010)


def default_device():
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


class Normalize(nn.Module):
    """Per-channel normalization as the first layer, so the model takes images in [0, 1]."""

    def __init__(self, mean, std):
        super().__init__()
        self.register_buffer('mean', torch.tensor(mean).view(1, -1, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, -1, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std


def cifar_resnet18(num_classes=10):
    """ResNet-18 for CIFAR that takes images in [0, 1]."""
    return nn.Sequential(Normalize(CIFAR10_MEAN, CIFAR10_STD), ResNet18(num_classes=num_classes))


def find_dataset_root(folder='cifar-10-batches-py', search_dirs=('/kaggle/input',)):
    """Return the parent of `folder` if a copy is found under `search_dirs` (e.g. a Kaggle
    dataset attached to the notebook), else None."""
    for d in search_dirs:
        hits = glob.glob(os.path.join(d, '**', folder), recursive=True)
        if hits:
            return os.path.dirname(hits[0])
    return None


def read_vision_dataset(path, batch_size=128, num_workers=2, dataset='CIFAR10', augment=True,
                        download=True):
    """Train and test loaders with images in [0, 1].

    augment: random crop (padding 4) and horizontal flip on the training set, the standard
        CIFAR recipe. The original repo used none.
    download: set False when `path` is read-only and already holds the data (Kaggle input).
    """
    test_tf = transforms.ToTensor()
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ]) if augment else test_tf

    ds = getattr(datasets, dataset)
    trainset = ds(root=path, train=True, download=download, transform=train_tf)
    testset = ds(root=path, train=False, download=download, transform=test_tf)
    kw = dict(num_workers=num_workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=num_workers > 0)
    trainloader = DataLoader(trainset, batch_size=batch_size, shuffle=True, drop_last=True, **kw)
    testloader = DataLoader(testset, batch_size=batch_size, shuffle=False, **kw)
    return trainloader, testloader


def pgd(net, x, y, eps=8 / 255, step_size=2 / 255, num_steps=20, random_start=True):
    """l_inf PGD (Madry et al.) on images in [0, 1]. Returns the adversarial images.

    The model is put in eval mode; its parameters get no gradient.
    """
    was_training = net.training
    net.eval()
    x = x.detach()
    delta = torch.zeros_like(x)
    if random_start:
        delta.uniform_(-eps, eps)
    delta = ((x + delta).clamp(0, 1) - x).requires_grad_(True)
    for _ in range(num_steps):
        loss = F.cross_entropy(net(x + delta), y)
        grad, = torch.autograd.grad(loss, delta)
        with torch.no_grad():
            delta += step_size * grad.sign()
            delta.clamp_(-eps, eps)
            delta.copy_((x + delta).clamp(0, 1) - x)
    net.train(was_training)
    return (x + delta).detach()


def evaluate(net, loader, device=None, eps=8 / 255, step_size=2 / 255, num_steps=20,
             n_max=None):
    """Clean and PGD accuracy (in %) on the first `n_max` points of `loader` (all if None).
    eps=0 skips the attack."""
    device = device or default_device()
    was_training = net.training
    net.eval()
    clean = adv = total = 0
    for x, y in loader:
        if n_max is not None and total >= n_max:
            break
        if n_max is not None:
            x, y = x[:n_max - total], y[:n_max - total]
        x, y = x.to(device), y.to(device)
        with torch.no_grad():
            clean += (net(x).argmax(1) == y).sum().item()
        if eps > 0:
            x_adv = pgd(net, x, y, eps=eps, step_size=step_size, num_steps=num_steps)
            with torch.no_grad():
                adv += (net(x_adv).argmax(1) == y).sum().item()
        total += y.size(0)
    net.train(was_training)
    return 100. * clean / total, (100. * adv / total if eps > 0 else None)


def save_checkpoint(path, **state):
    """torch.save through a temporary file, so an interrupted save never leaves a broken file."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + '.tmp'
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, device=None):
    # Our own files only: they hold optimizer/scheduler states and Python lists.
    return torch.load(path, map_location=device or default_device(), weights_only=False)
