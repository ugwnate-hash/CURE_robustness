# CURE for adversarial vulnerability
CURE is a deep network training algorithm via a curvature regularizer. Networks trained using CURE can achieve significant adversarial robustness.

### This version
---
Updated for current PyTorch (2.x) and aligned with Section 4 of the paper. Main changes:

| | Original repo | Now (paper) |
|---|---|---|
| Regularizer | `‖∇ℓ(x+hz) − ∇ℓ(x)‖` of the batch-mean loss (each sample's gradient divided by the batch size) | `‖∇ℓ(x+hz) − ∇ℓ(x)‖²` per sample, averaged over the batch |
| Units of `h` | normalized inputs | images in `[0, input_scale]`, default 255 as in the paper; check with `calibrate` |
| `γ`, `h` | `lambda_=1`; `h` = 0.1, 0.4, 0.8, 1.8, 3 | `gamma=4`; `h` ramps linearly from 0 to 1.5 over 5 epochs, then 1.5 |
| Optimizer | Adam, constant lr 1e-4, 10 epochs | Adam, lr decays from 1e-4 to 1e-6 over 20 epochs |
| Starting point | missing checkpoint `ckpt.t7` | `CURE.pretrain.pretrain` (SGD + cosine, crop/flip) |
| PGD test | in normalized space, `ε ≈ 8/255` via ×5, rescaled after clipping | on `[0,1]` images, `ε = 8/255`, step `2/255`, 20 steps, exact clipping |
| Test curvature | at the current epoch's `h`, times λ | at a fixed `h_eval`, comparable across epochs and models |
| Saved model | best test PGD accuracy (test-set selection) | every epoch, resumable; the last one is kept |
| Device | `cuda` hard-coded | CUDA if available, else CPU |

The model takes images in `[0, 1]`: `utils.utils.cifar_resnet18()` puts the CIFAR normalization
inside the network.

```python
from utils.utils import read_vision_dataset, cifar_resnet18
from CURE.pretrain import pretrain
from CURE.CURE import CURELearner, calibrate

trainloader, testloader = read_vision_dataset('./data')
net = cifar_resnet18()
pretrain(net, trainloader, testloader, epochs=60, checkpoint='ckpt/pretrain.pt')
calibrate(net, trainloader)                       # CE vs gamma * L_r for input_scale 255 and 1
learner = CURELearner(net, trainloader, testloader, gamma=4, h=1.5, input_scale=255)
learner.fit(epochs=20, checkpoint='ckpt/cure.pt')
learner.plot_results()
```

### Dependencies
---
`pip install -r requirements.txt` (torch ≥ 2.0, torchvision, numpy, matplotlib, tqdm). On Colab
and Kaggle these are preinstalled: add the repo to `sys.path` instead of installing it.

The notebooks in `notebooks/` are from the original repo and use its old API.


### Reference 
----
"[Robustness via curvature regularization, and vice versa](https://arxiv.org/abs/1811.09716) ", SM. Moosavi-Dezfooli, A. Fawzi, J. Uesato, and P. Frossard, _CVPR 2019_.
