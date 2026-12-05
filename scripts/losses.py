# losses.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class VGGPerceptualLoss(nn.Module):
    """
    Uses VGG16 relu2_2 features. Works on single-channel MRI by
    repeating to 3 channels — features transfer fine.
    """
    def __init__(self, device):
        super().__init__()
        vgg = models.vgg16(weights=models.VGG16_Weights.DEFAULT).features
        self.slice = nn.Sequential(*list(vgg.children())[:9]).to(device)
        for p in self.parameters():
            p.requires_grad = False

    def forward(self, pred, target):
        # pred/target: (B, 1, H, W), values in [0,1]
        pred_3   = pred.repeat(1, 3, 1, 1)
        target_3 = target.repeat(1, 3, 1, 1)
        return F.l1_loss(self.slice(pred_3), self.slice(target_3))


def ssim_loss(pred, target, window_size=11, reduction='mean'):
    """
    Simple differentiable SSIM loss. Returns 1 - SSIM (lower = better).
    """
    C1, C2 = 0.01**2, 0.03**2
    pad = window_size // 2

    mu_p = F.avg_pool2d(pred,   window_size, stride=1, padding=pad)
    mu_t = F.avg_pool2d(target, window_size, stride=1, padding=pad)

    mu_p2  = mu_p * mu_p
    mu_t2  = mu_t * mu_t
    mu_pt  = mu_p * mu_t

    sig_p  = F.avg_pool2d(pred   * pred,   window_size, stride=1, padding=pad) - mu_p2
    sig_t  = F.avg_pool2d(target * target, window_size, stride=1, padding=pad) - mu_t2
    sig_pt = F.avg_pool2d(pred   * target, window_size, stride=1, padding=pad) - mu_pt

    ssim_map = ((2 * mu_pt + C1) * (2 * sig_pt + C2)) / \
               ((mu_p2 + mu_t2 + C1) * (sig_p + sig_t + C2))

    val = ssim_map.mean() if reduction == 'mean' else ssim_map
    return 1.0 - val


def masked_l1(pred, target, mask):
    diff = (pred - target).abs() * mask
    return diff.sum() / (mask.sum() + 1e-8)

def full_l1(pred, target):
    return (pred - target).abs().mean()

def boundary_l1(pred, target, mask, k=9):
    dilated = F.max_pool2d(mask, k, stride=1, padding=k//2)
    ring    = (dilated - mask).clamp(0, 1)
    return masked_l1(pred, target, ring)