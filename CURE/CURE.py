"""CURE: "Robustness via curvature regularization, and vice versa"
(Moosavi-Dezfooli, Fawzi, Uesato & Frossard, CVPR 2019, https://arxiv.org/abs/1811.09716).

This version follows Section 4 of the paper. Differences from the original repo:

* Regularizer: L_r = ||grad l(x + h z) - grad l(x)||_2^2 per sample (squared, as in the paper),
  averaged over the batch. The original took the norm without squaring, of the gradient of the
  batch-*mean* loss, which divides every sample's gradient by the batch size.
  z = sign(grad l(x)) / ||sign(grad l(x))||_2 and is treated as a constant, as before.
* Units: h and the input gradients are measured on images with pixels in [0, input_scale].
  The paper says "pixel values are in [0, 255]", hence the default input_scale=255. The model
  itself takes images in [0, 1] (see utils.cifar_resnet18). Use `calibrate` to see how large
  gamma * L_r is next to the cross-entropy before a long run.
* Schedule (paper defaults): gamma=4 (ResNet-18), Adam, learning rate decaying from 1e-4 to
  1e-6 over 20 epochs (exponentially here; the paper does not give the shape), h increased
  linearly from 0 to 1.5 over the first 5 epochs (per iteration here), then kept at 1.5.
* Evaluation: PGD(20) at eps = 8/255 on [0, 1] images with exact clipping (utils.pgd).
  The test curvature is measured at a fixed h (h_eval), so it is comparable across epochs and
  across models. The original selected the checkpoint with the best test PGD accuracy; this
  version saves every epoch (for resuming) and keeps the last model.
* Each step needs 3 forward passes (CE in train mode, then l(x) and l(x + h z) in eval mode)
  instead of 4: grad l(x) is computed once and reused for z and for L_r.
"""
import os

import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from utils.utils import default_device, evaluate, load_checkpoint, save_checkpoint


def input_gradient(net, x, y, create_graph):
    """Per-sample gradients of the cross-entropy w.r.t. the inputs (in [0, 1] units).
    The model must be in eval mode, so that samples do not interact through batch norm."""
    x = x.detach().requires_grad_(True)
    loss = F.cross_entropy(net(x), y, reduction='sum')   # sum: each sample keeps its own gradient
    g, = torch.autograd.grad(loss, x, create_graph=create_graph)
    return g


def cure_regularizer(net, x, y, h, input_scale=255., create_graph=True):
    """CURE regularizer, per sample, in the units of images in [0, input_scale].

    Returns (L_r, ||grad l(x)||), both of shape (batch,):
        L_r = ||grad l(x + h z) - grad l(x)||^2,   z = sign(grad l(x)) / ||sign(grad l(x))||.
    With create_graph=True, L_r can be backpropagated to the weights (double backprop).
    """
    was_training = net.training
    net.eval()
    s = float(input_scale)
    g = input_gradient(net, x, y, create_graph) / s          # gradient w.r.t. pixels in [0, s]
    z = torch.sign(g.detach())
    z = z / z.flatten(1).norm(dim=1).clamp_min(1e-12).view(-1, *[1] * (x.dim() - 1))
    x_pos = x.detach() + (h / s) * z                         # a step of l2 norm h in [0, s] units
    g_pos = input_gradient(net, x_pos, y, create_graph) / s
    reg = (g_pos - g).flatten(1).pow(2).sum(dim=1)
    net.train(was_training)
    return reg, g.detach().flatten(1).norm(dim=1)


def measure_curvature(net, loader, h, input_scale=255., device=None, n_max=1000):
    """Mean L_r (at step h) and mean input-gradient norm over the first n_max points."""
    device = device or default_device()
    regs, norms, total = [], [], 0
    for x, y in loader:
        if total >= n_max:
            break
        x, y = x[:n_max - total].to(device), y[:n_max - total].to(device)
        reg, gn = cure_regularizer(net, x, y, h, input_scale, create_graph=False)
        regs.append(reg.detach())
        norms.append(gn)
        total += y.size(0)
    return torch.cat(regs).mean().item(), torch.cat(norms).mean().item()


def calibrate(net, loader, gamma=4., h=1.5, input_scales=(255., 1.), device=None, n_batches=4):
    """Print the cross-entropy next to gamma * L_r for a few unit conventions, to check that the
    regularizer is neither negligible nor overwhelming before a long run. Returns a dict."""
    device = device or default_device()
    out = {}
    batches = []
    for i, (x, y) in enumerate(loader):
        if i >= n_batches:
            break
        batches.append((x.to(device), y.to(device)))
    net.eval()
    with torch.no_grad():
        ce = sum(F.cross_entropy(net(x), y).item() for x, y in batches) / len(batches)
    for s in input_scales:
        reg = sum(cure_regularizer(net, x, y, h, s, create_graph=False)[0].mean().item()
                  for x, y in batches) / len(batches)
        out[s] = {'ce': ce, 'gamma_reg': gamma * reg, 'ratio': gamma * reg / max(ce, 1e-12)}
        print(f'input_scale={s:g}: CE = {ce:.4f}, gamma * L_r = {gamma * reg:.4g} '
              f'(ratio {out[s]["ratio"]:.3g})')
    return out


class CURELearner:
    def __init__(self, net, trainloader, testloader, device=None, gamma=4., h=1.5,
                 h_ramp_epochs=5, input_scale=255., h_eval=None, eps=8 / 255,
                 pgd_step_size=2 / 255, pgd_steps=20, n_eval=1000):
        """
        net: model taking images in [0, 1] (e.g. utils.cifar_resnet18()), ideally pre-trained.
        gamma: weight of the regularizer (paper: 4 for ResNet-18, 8 for WideResNet-28x10).
            gamma=0 gives plain fine-tuning with the same schedule, as a control.
        h: final finite-difference step, reached linearly over `h_ramp_epochs` epochs.
        input_scale: pixel range in which h and the gradients are measured (paper: 255).
        h_eval: step used to report the test curvature (default: h).
        eps, pgd_step_size, pgd_steps: PGD used for the per-epoch test, on [0, 1] images.
        n_eval: number of test points used by `test` (None: whole test set).
        """
        self.device = torch.device(device) if device else default_device()
        self.net = net.to(self.device)
        self.trainloader, self.testloader = trainloader, testloader
        self.gamma, self.h, self.h_ramp_epochs = gamma, h, h_ramp_epochs
        self.input_scale = input_scale
        self.h_eval = h if h_eval is None else h_eval
        self.eps, self.pgd_step_size, self.pgd_steps = eps, pgd_step_size, pgd_steps
        self.n_eval = n_eval
        self.history = {k: [] for k in (
            'h', 'lr', 'train_loss', 'train_ce', 'train_reg', 'train_acc',
            'test_acc_clean', 'test_acc_adv', 'test_curv', 'test_grad_norm')}

    def config(self):
        return {k: getattr(self, k) for k in (
            'gamma', 'h', 'h_ramp_epochs', 'input_scale', 'h_eval', 'eps', 'pgd_step_size',
            'pgd_steps', 'n_eval')}

    def h_at(self, step, steps_per_epoch):
        ramp = max(self.h_ramp_epochs * steps_per_epoch, 1)
        return self.h * min(1., (step + 1) / ramp)

    def fit(self, epochs=20, lr=1e-4, lr_final=1e-6, checkpoint=None):
        """Fine-tune with CURE. If `checkpoint` is given, the state is saved there after every
        epoch, and a run found there is resumed."""
        self.optimizer = torch.optim.Adam(self.net.parameters(), lr=lr)
        decay = (lr_final / lr) ** (1. / max(epochs - 1, 1))
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(self.optimizer, decay)
        start = 0
        if checkpoint and os.path.exists(checkpoint):
            st = load_checkpoint(checkpoint, self.device)
            if st.get('epochs', epochs) != epochs:
                raise ValueError(f'{checkpoint} was started with epochs={st["epochs"]}; resume '
                                 f'with the same value (the learning-rate schedule depends on it)')
            self.net.load_state_dict(st['net'])
            self.optimizer.load_state_dict(st['optimizer'])
            self.scheduler.load_state_dict(st['scheduler'])
            self.history = st['history']
            start = st['epoch']
            print(f'Resumed from {checkpoint}: {start}/{epochs} epochs done')
        for epoch in range(start, epochs):
            self._train_epoch(epoch)
            self.test(epoch)
            self.scheduler.step()
            if checkpoint:
                save_checkpoint(checkpoint, net=self.net.state_dict(),
                                optimizer=self.optimizer.state_dict(),
                                scheduler=self.scheduler.state_dict(), epoch=epoch + 1,
                                epochs=epochs, history=self.history, config=self.config())
        return self.history

    def _train_epoch(self, epoch):
        n = len(self.trainloader)
        loss_sum = ce_sum = reg_sum = 0.
        correct = total = 0
        lr = self.optimizer.param_groups[0]['lr']
        bar = tqdm(self.trainloader, desc=f'epoch {epoch}', mininterval=30)
        for i, (x, y) in enumerate(bar):
            x, y = x.to(self.device), y.to(self.device)
            h = self.h_at(epoch * n + i, n)

            self.net.train()
            logits = self.net(x)
            ce = F.cross_entropy(logits, y)
            if self.gamma > 0:
                reg = cure_regularizer(self.net, x, y, h, self.input_scale)[0].mean()
            else:
                reg = torch.zeros((), device=self.device)
            loss = ce + self.gamma * reg

            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()

            loss_sum += loss.item()
            ce_sum += ce.item()
            reg_sum += reg.item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
            bar.set_postfix(loss=loss_sum / (i + 1), reg=reg_sum / (i + 1), h=h)

        hist = self.history
        hist['h'].append(h)
        hist['lr'].append(lr)
        hist['train_loss'].append(loss_sum / n)
        hist['train_ce'].append(ce_sum / n)
        hist['train_reg'].append(reg_sum / n)
        hist['train_acc'].append(100. * correct / total)

    def test(self, epoch=None):
        """Clean accuracy, PGD accuracy and curvature (at h_eval) on n_eval test points."""
        clean, adv = evaluate(self.net, self.testloader, self.device, eps=self.eps,
                              step_size=self.pgd_step_size, num_steps=self.pgd_steps,
                              n_max=self.n_eval)
        curv, gnorm = measure_curvature(self.net, self.testloader, self.h_eval, self.input_scale,
                                        self.device, n_max=self.n_eval or 10 ** 9)
        hist = self.history
        hist['test_acc_clean'].append(clean)
        hist['test_acc_adv'].append(adv)
        hist['test_curv'].append(curv)
        hist['test_grad_norm'].append(gnorm)
        tag = '' if epoch is None else f'epoch {epoch}: '
        print(f'{tag}clean = {clean:.2f}%, PGD({self.pgd_steps}) = {adv:.2f}%, '
              f'curvature(h={self.h_eval:g}) = {curv:.4g}, |grad| = {gnorm:.4g}')
        return clean, adv, curv

    def import_model(self, path):
        """Load weights from a checkpoint (dict with key 'net') or a plain state dict."""
        st = load_checkpoint(path, self.device)
        self.net.load_state_dict(st['net'] if 'net' in st else st)

    def plot_results(self, save_path=None):
        hist = self.history
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        ax = axes[0]
        ax.plot(hist['train_acc'], lw=2, label='train (clean)')
        ax.plot(hist['test_acc_clean'], lw=2, label='test (clean)')
        ax.plot(hist['test_acc_adv'], lw=2, label=f'test (PGD{self.pgd_steps})')
        ax.set(title='Accuracy (%)', xlabel='epoch')
        ax = axes[1]
        ax.plot(hist['train_reg'], lw=2, label='train $L_r$ (current h)')
        ax.plot(hist['test_curv'], lw=2, label=f'test $L_r$ (h={self.h_eval:g})')
        ax.set(title='Curvature', xlabel='epoch', yscale='log')
        ax = axes[2]
        ax.plot(hist['train_loss'], lw=2, label=r'train CE + $\gamma L_r$')
        ax.plot(hist['train_ce'], lw=2, label='train CE')
        ax.set(title='Loss', xlabel='epoch')
        for ax in axes:
            ax.grid(True)
            ax.legend()
        fig.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.show()
        return fig
