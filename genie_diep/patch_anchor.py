"""Opt-in training helpers for fixed TRAIN-only 16-symbol RGB patch targets.

Prototype row indices are the actual VQ code IDs. These functions add no head,
initialization, model state, file access or inference behavior. Callers own the
training-only provenance of the fixed prototypes and any outer loss coefficient.
"""
import math
from numbers import Real

import torch
from torch.nn import functional as F


def _floating(value, name):
    if not isinstance(value, torch.Tensor) or not value.is_floating_point():
        raise TypeError(f"{name} must be a floating-point tensor")
    if not torch.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite values")


def _rgb_range(value, name):
    if ((value < 0) | (value > 1)).any():
        raise ValueError(f"{name} must contain RGB values in [0, 1]")


@torch.no_grad()
def patch_targets(frames, centers):
    """Return long IDs [B,T,H/4,W/4] for frames [B,T,3,H,W].

    ``centers`` must be fixed TRAIN-only RGB prototypes [16,48] in HWC
    (dy,dx,channel) order. Assignment uses the reference float32 squared-norm
    expansion, including its first-index tie rule; labels never carry gradients.
    """
    _floating(frames, "frames")
    _floating(centers, "centers")
    if frames.ndim != 5 or frames.shape[2] != 3 or any(n == 0 for n in frames.shape):
        raise ValueError("frames must have nonempty shape [B,T,3,H,W]")
    if frames.shape[-2] % 4 or frames.shape[-1] % 4:
        raise ValueError("frame height and width must be divisible by 4")
    if centers.shape != (16, 48):
        raise ValueError("centers must have shape [16,48]")
    if frames.device != centers.device:
        raise ValueError("frames and centers must be on the same device")
    _rgb_range(frames, "frames")
    _rgb_range(centers, "centers")
    b, t, _, height, width = frames.shape
    with torch.autocast(device_type=frames.device.type, enabled=False):
        patches = frames.float().reshape(b, t, 3, height // 4, 4, width // 4, 4)
        patches = patches.permute(0, 1, 3, 5, 4, 6, 2).reshape(-1, 48)
        prototypes = centers.float()
        distances = (patches.square().sum(-1, keepdim=True)
                     + prototypes.square().sum(-1)[None, :]
                     - 2 * patches @ prototypes.T)
        return distances.argmin(-1).reshape(b, t, height // 4, width // 4)


def anchor_loss(features, codebook, targets, temperature=0.01):
    """Unscaled present-class-balanced CE on the actual cosine VQ scores.

    Features are [B,T,h,w,dim], codebook [16,dim], and targets long [B,T,h,w].
    Each present class contributes its per-site mean equally; absent classes
    still participate in the softmax. Float32 normalization matches VQ's default
    epsilon. Gradients reach features and trainable codebook rows only.
    """
    _floating(features, "features")
    _floating(codebook, "codebook")
    if features.ndim != 5 or any(n == 0 for n in features.shape):
        raise ValueError("features must have nonempty shape [B,T,h,w,dim]")
    if codebook.shape != (16, features.shape[-1]):
        raise ValueError("codebook must have shape [16,dim] matching features")
    if not isinstance(targets, torch.Tensor) or targets.dtype != torch.long:
        raise TypeError("targets must be a torch.long tensor")
    if targets.shape != features.shape[:-1]:
        raise ValueError("targets must match feature shape [B,T,h,w]")
    if features.device != codebook.device or features.device != targets.device:
        raise ValueError("features, codebook and targets must be on the same device")
    if ((targets < 0) | (targets >= 16)).any():
        raise ValueError("targets must contain code IDs in [0, 15]")
    if (isinstance(temperature, bool) or not isinstance(temperature, Real)
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("temperature must be a finite positive real number")
    with torch.autocast(device_type=features.device.type, enabled=False):
        z = F.normalize(features.float(), dim=-1)
        code = F.normalize(codebook.float(), dim=-1)
        logits = (z @ code.T).reshape(-1, 16) / temperature
        if not torch.isfinite(logits).all():
            raise ValueError("float32 cosine logits must remain finite")
        labels = targets.detach().reshape(-1)
        losses = F.cross_entropy(logits, labels, reduction="none")
        counts = torch.bincount(labels, minlength=16)
        sums = losses.new_zeros(16).scatter_add(0, labels, losses)
        present = counts > 0
        loss = (sums[present] / counts[present]).mean()
        if not torch.isfinite(loss):
            raise ValueError("float32 cross-entropy loss must remain finite")
        return loss
