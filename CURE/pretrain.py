"""Normal training of the starting network. The paper fine-tunes a pre-trained ResNet-18
(94.9% clean accuracy on CIFAR-10, Table 2); the repo does not ship that checkpoint.

Standard recipe: SGD (momentum 0.9, Nesterov), weight decay 5e-4, learning rate 0.1 with cosine
decay, random crop + flip (see utils.read_vision_dataset), mixed precision on GPU.
"""
import os

import torch
import torch.nn.functional as F
from tqdm.auto import tqdm

from utils.utils import default_device, evaluate, load_checkpoint, save_checkpoint


def pretrain(net, trainloader, testloader, epochs=60, lr=0.1, momentum=0.9, weight_decay=5e-4,
             device=None, checkpoint=None, amp=True):
    """Train `net` with cross-entropy. If `checkpoint` is given, the state is saved there after
    every epoch and a run found there is resumed. Returns the history dict."""
    device = torch.device(device) if device else default_device()
    net.to(device)
    use_amp = amp and device.type == 'cuda'
    opt = torch.optim.SGD(net.parameters(), lr=lr, momentum=momentum, nesterov=True,
                          weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    history = {'train_loss': [], 'train_acc': [], 'test_acc': []}
    start = 0
    if checkpoint and os.path.exists(checkpoint):
        st = load_checkpoint(checkpoint, device)
        if st.get('epochs', epochs) != epochs:
            raise ValueError(f'{checkpoint} was started with epochs={st["epochs"]}; resume with '
                             f'the same value (the learning-rate schedule depends on it)')
        net.load_state_dict(st['net'])
        opt.load_state_dict(st['optimizer'])
        sched.load_state_dict(st['scheduler'])
        scaler.load_state_dict(st['scaler'])
        history, start = st['history'], st['epoch']
        print(f'Resumed from {checkpoint}: {start}/{epochs} epochs done')

    for epoch in range(start, epochs):
        net.train()
        loss_sum, correct, total = 0., 0, 0
        for x, y in tqdm(trainloader, desc=f'pretrain {epoch}', mininterval=30):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = net(x)
                loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            loss_sum += loss.item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.size(0)
        sched.step()
        test_acc, _ = evaluate(net, testloader, device, eps=0)
        history['train_loss'].append(loss_sum / len(trainloader))
        history['train_acc'].append(100. * correct / total)
        history['test_acc'].append(test_acc)
        print(f'pretrain epoch {epoch}: loss = {history["train_loss"][-1]:.3f}, '
              f'train = {history["train_acc"][-1]:.2f}%, test = {test_acc:.2f}%')
        if checkpoint:
            save_checkpoint(checkpoint, net=net.state_dict(), optimizer=opt.state_dict(),
                            scheduler=sched.state_dict(), scaler=scaler.state_dict(),
                            epoch=epoch + 1, epochs=epochs, history=history)
    return history
