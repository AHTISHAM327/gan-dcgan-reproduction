"""CelebA faces at 64x64, decoded ONCE and kept in one cache file in Drive. Owner: Quratulain.

Why: Colab has only 2 CPU cores, so opening 50,000 JPEG files every epoch is slow. We decode them once
(CenterCrop 178 -> Resize 64, the same steps as CelebAFaces in data.py), store them as uint8 [N, 3, 64, 64]
and train from memory. Splits: the first 50,000 faces of the official train split (0) and the first
5,000 faces of the official validation split (1). The test split (2) is not used.
"""
import os
import time

import torch
from torch.utils.data import Dataset, DataLoader, Subset

from src.data import DRIVE_DATA, CELEBA_ZIP, prepare_celeba, CelebAFaces

CACHE = os.path.join(DRIVE_DATA, 'celeba64_cache.pt')


def build_cache(path=CACHE, n_train=50000, n_valid=5000, zip_path=CELEBA_ZIP, work_dir='/content/celeba', batch=500):
    """Decode the faces once and save them in one file (about 0.7 GB, 5-10 min on Colab)."""
    if os.path.exists(path):
        print('Cache already exists, nothing to do:', path)
        return path
    t0 = time.time()
    img_dir, part_csv = prepare_celeba(zip_path, work_dir)      # copy the zip from Drive + unzip (2-4 min)
    out = {}
    for key, split, n in (('train', 0, n_train), ('valid', 1, n_valid)):
        ds = CelebAFaces(img_dir, part_csv, split=split)       # float images in [-1, 1]
        n = min(n, len(ds))
        loader = DataLoader(Subset(ds, range(n)), batch_size=batch, shuffle=False, num_workers=2)
        chunks = [((x + 1) * 127.5).round().clamp(0, 255).to(torch.uint8) for x, _ in loader]
        out[key] = torch.cat(chunks)
        print(f'{key}: {tuple(out[key].shape)} {out[key].dtype} ({time.time() - t0:.0f}s)')
    out['info'] = {'size': 64, 'crop': 178, 'train_split': 0, 'valid_split': 1}
    tmp = path + '.tmp'
    torch.save(out, tmp)
    os.replace(tmp, path)                   # write fully, then rename: never a half-written cache
    print(f'Saved {path}: {os.path.getsize(path) / 1e9:.2f} GB in {time.time() - t0:.0f}s')
    return path


class CelebA64(Dataset):
    """Faces from the cache. scale='pm1' -> values in [-1, 1] (DCGAN, tanh output);
    scale='01' -> values in [0, 1] (MLP GAN, sigmoid output). Returns (image, -1): CelebA has no class labels."""

    def __init__(self, images_uint8, scale='pm1'):
        assert scale in ('pm1', '01')
        self.x, self.scale = images_uint8, scale

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        x = self.x[i].float().div(255.0)
        return (x * 2 - 1 if self.scale == 'pm1' else x), -1


_LOADED = {}        # the file is read only once per Colab session


def load_celeba64(path=CACHE, scale='pm1', n_train=None):
    """Returns (train, valid) datasets: 50,000 and 5,000 faces, float32 [3, 64, 64]."""
    if path not in _LOADED:
        assert os.path.exists(path), f'{path} not found: run quratulain/m4_celeba_cache.ipynb first.'
        data = torch.load(path, map_location='cpu')
        for key in ('train', 'valid'):
            assert data[key].dtype == torch.uint8 and tuple(data[key].shape[1:]) == (3, 64, 64), f'bad cache ({key})'
        _LOADED[path] = data
    data = _LOADED[path]
    train = data['train'] if n_train is None else data['train'][:n_train]
    return CelebA64(train, scale), CelebA64(data['valid'], scale)
