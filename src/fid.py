"""FID (Frechet Inception Distance): our measuring tool for M4. Owner: Quratulain.

FID passes real and generated images through the Inception network, then compares the two clouds of
2048 features (their mean and covariance). Lower = generated images look more like real ones; 0 = same.
We use 5,000 real and 5,000 generated images (FID-5k). That is fine for comparing OUR runs with each
other, but not with numbers in papers (they use 50,000 images, which gives lower values).
MNIST digits are grey: we copy the 1 channel 3 times because Inception expects colour images.
Needs: pip install torchmetrics torch-fidelity (the notebooks do it).
"""
import torch
from torchmetrics.image.fid import FrechetInceptionDistance

from src.train import sample_noise


def to_unit_range(x, value_range):
    """Images in value_range (e.g. (-1, 1), (0, 1) or (0, 255)) -> float in [0, 1], 3 channels."""
    lo, hi = value_range
    x = ((x.float() - lo) / (hi - lo)).clamp(0, 1)
    return x.repeat(1, 3, 1, 1) if x.shape[1] == 1 else x


_METRICS = {}       # the real images' features are computed once per session and reused


def _metric(real, real_range, n, device, batch):
    key = (tuple(real.shape), n, str(device))
    if key not in _METRICS:
        m = FrechetInceptionDistance(feature=2048, normalize=True, reset_real_features=False).to(device)
        for i in range(0, n, batch):
            m.update(to_unit_range(real[i:i + batch].to(device), real_range), real=True)
        _METRICS[key] = m
    m = _METRICS[key]
    m.reset()           # forgets old fakes only (reset_real_features=False keeps the real features)
    return m


@torch.no_grad()
def compute_fid(G, real, real_range, fake_range, n=5000, noise='normal', z_dim=None, seed=0, device=None, batch=100):
    """FID between n real images and n images from G.
    real: tensor [N, C, H, W] with values in real_range. fake_range: G's output range ((0, 1) sigmoid, (-1, 1) tanh).
    noise must be the same kind G was trained with ('uniform' for the MLP GAN, 'normal' for DCGAN)."""
    device = device or next(G.parameters()).device
    n = min(n, len(real))
    m = _metric(real, real_range, n, device, batch)
    G.eval()                                    # batch norm uses its running averages
    z_dim = z_dim or G.z_dim
    torch.manual_seed(seed)
    for i in range(0, n, batch):
        fake = G(sample_noise(min(batch, n - i), z_dim, noise, device)).float()
        if not torch.isfinite(fake).all():
            print('G makes NaN/inf values (training broke down): FID = nan')
            return float('nan')
        m.update(to_unit_range(fake, fake_range), real=False)
    return m.compute().item()
