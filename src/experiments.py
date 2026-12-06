"""M4 experiments (ablations): change ONE setting, keep everything else the same, compare FID. Owner: Rija.

MNIST runs:  our MLP GAN with the GAN paper's settings (SGD lr 0.1, batch 100, uniform noise), 30 epochs,
             scored with FID-5k (vs 5,000 test digits) and the Parzen score (vs the 10,000 test digits).
CelebA runs: our DCGAN (Adam lr 2e-4, batch 128, normal noise) on the 50,000-face cache, 5 epochs,
             scored with FID-5k (vs the 5,000 validation faces).
Every run saves to Drive: curves + samples (figures/m4_ablations), one result row (results/m4/<dataset>_<run>.csv)
and G's weights (checkpoints/m4_ablations). Running a finished run again only prints its saved row.
If Colab disconnects during a run, run the same cell again: training continues from the last saved epoch.
"""
import glob
import math
import os
import time

import matplotlib.pyplot as plt
import pandas as pd
import torch

from src.data import DRIVE_DATA, MNISTFromIdx, make_loader
from src.celeba64 import load_celeba64
from src.evaluate import generate_samples, choose_sigma, parzen_ll
from src.fid import compute_fid
from src.models import (MLPGenerator, MLPDiscriminator, init_mlp_like_paper,
                        DCGANGenerator, DCGANDiscriminator, dcgan_init)
from src.train import GANTrainer, set_seed
from src.viz import plot_curves, show_grid

ROOT = os.path.dirname(DRIVE_DATA)                       # .../gan-dcgan-reproduction-data
RESULTS = os.path.join(ROOT, 'results', 'm4')
FIGS = os.path.join(ROOT, 'figures', 'm4_ablations')
CKPTS = os.path.join(ROOT, 'checkpoints', 'm4_ablations')

# The two baselines. Every ablation run changes exactly ONE of these settings.
MNIST_BASE = dict(use_bn=False, slope=0.0, d_steps=1, z_dim=100, real_label=1.0, momentum=0.5)
CELEBA_BASE = dict(use_bn=True, slope=0.2, d_steps=1, z_dim=100, real_label=1.0, beta1=0.5)


def _describe(change):
    return ', '.join(f'{k}={v}' for k, v in change.items()) or 'nothing (baseline)'


def _start(dataset, name, owner, change, base, epochs, redo):
    """Checks the settings. Returns (settings, result file); settings is None if the run is already done."""
    bad = set(change) - set(base)
    assert not bad, f'Unknown setting {bad}. You can change: {list(base)}'
    out_csv = os.path.join(RESULTS, f'{dataset}_{name}.csv')
    if os.path.exists(out_csv) and not redo:
        return None, out_csv
    for d in (RESULTS, FIGS, CKPTS):
        os.makedirs(d, exist_ok=True)
    print(f'{dataset.upper()} run "{name}" by {owner} | changed: {_describe(change)} | {epochs} epochs')
    return {**base, **change}, out_csv


def _saved(out_csv):
    row = pd.read_csv(out_csv).iloc[0].to_dict()
    print(f'Already done, nothing trained. Saved result in {out_csv}:\n{row}')
    return row


def _finish(dataset, name, owner, change, trainer, hist, fid, out_csv, ck, value_range, parzen=None, parzen_se=None):
    """Saves curves, samples, the result row and G; deletes the full checkpoint."""
    title = f'{dataset.upper()} · {name} · changed: {_describe(change)}'
    plot_curves(hist, path=os.path.join(FIGS, f'{dataset}_{name}_curves.png'), title=title)
    with torch.no_grad():
        trainer.G.eval()
        show_grid(trainer.G(trainer.fixed_z).float().cpu(), title=title, value_range=value_range,
                  path=os.path.join(FIGS, f'{dataset}_{name}_samples.png'))
    row = {'dataset': dataset, 'run': name, 'owner': owner, 'change': _describe(change), 'epochs': hist['epoch'][-1],
           'fid': round(fid, 2), 'parzen': parzen, 'parzen_se': parzen_se,
           'd_real': round(hist['d_real'][-1], 3), 'd_fake': round(hist['d_fake'][-1], 3),
           'val_d_real': round(hist['val_d_real'][-1], 3),
           'sec_per_epoch': round(sum(hist['time_s']) / len(hist['time_s']), 1),
           'date': time.strftime('%Y-%m-%d %H:%M')}
    pd.DataFrame([row]).to_csv(out_csv, index=False)
    torch.save(trainer.G.state_dict(), os.path.join(CKPTS, f'{dataset}_{name}_G.pt'))
    if os.path.exists(ck):
        os.remove(ck)       # the full checkpoint (G, D, optimizers) was only needed while training
    print(f'\nSaved result in {out_csv}:\n{row}')
    return row


def run_mnist(name, owner, epochs=30, seed=42, n_fid=5000, redo=False, **change):
    """One MNIST run. Example: run_mnist('bn_on', 'Ahtisham', use_bn=True)
    Settings you can change: use_bn (batch norm in G's hidden layers), slope (G's hidden activation, 0 = ReLU),
    d_steps (D steps per G step), z_dim (noise size), real_label (0.9 = label smoothing),
    momentum (SGD momentum; it plays the role of Adam's beta1)."""
    cfg, out_csv = _start('mnist', name, owner, change, MNIST_BASE, epochs, redo)
    if cfg is None:
        return _saved(out_csv)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    set_seed(seed)
    train, valid, test = (MNISTFromIdx(split=s) for s in ('train', 'valid', 'test'))
    G = MLPGenerator(z_dim=cfg['z_dim'], use_bn=cfg['use_bn'], slope=cfg['slope'])
    D = MLPDiscriminator()
    init_mlp_like_paper(G, D, pixel_mean=train.x.mean(0))
    ck = os.path.join(CKPTS, f'mnist_{name}.pt')
    trainer = GANTrainer(G, D, z_dim=cfg['z_dim'], noise='uniform', optimizer='sgd', lr=0.1,
                         momentum=cfg['momentum'], d_steps=cfg['d_steps'], real_label=cfg['real_label'],
                         ckpt_path=ck, sample_range=(0, 1), seed=seed, device=device)
    hist = trainer.fit(make_loader(train, batch_size=100, seed=seed, num_workers=0),
                       make_loader(valid, batch_size=100, shuffle=False, num_workers=0, drop_last=False),
                       epochs=epochs)
    print('Scoring: FID-5k, then the Parzen score ...')
    fid = compute_fid(trainer.G, test.x, (0, 1), (0, 1), n=n_fid, noise='uniform', device=device)
    mu = generate_samples(trainer.G, 10000, z_dim=cfg['z_dim'], noise='uniform', device=device)
    parzen = parzen_se = float('nan')
    if torch.isfinite(mu).all():
        sigma, _ = choose_sigma(mu, valid.x.reshape(len(valid), -1)[:1000].to(device))
        ll = parzen_ll(test.x.reshape(len(test), -1).to(device), mu, sigma)
        parzen, parzen_se = round(ll.mean().item(), 1), round((ll.std() / math.sqrt(len(ll))).item(), 1)
    return _finish('mnist', name, owner, change, trainer, hist, fid, out_csv, ck, (0, 1), parzen, parzen_se)


def run_celeba(name, owner, epochs=5, seed=42, n_fid=5000, redo=False, **change):
    """One CelebA run (DCGAN on the 50,000-face cache). Example: run_celeba('bn_off', 'Ahtisham', use_bn=False)
    Settings you can change: use_bn (batch norm in G and D), slope (D's LeakyReLU slope, 0 = plain ReLU),
    d_steps (D steps per G step), z_dim (noise size), real_label (0.9 = label smoothing), beta1 (Adam)."""
    cfg, out_csv = _start('celeba', name, owner, change, CELEBA_BASE, epochs, redo)
    if cfg is None:
        return _saved(out_csv)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    set_seed(seed)
    train, valid = load_celeba64()                       # faces in [-1, 1]
    G = DCGANGenerator(z_dim=cfg['z_dim'], use_bn=cfg['use_bn'])
    D = DCGANDiscriminator(use_bn=cfg['use_bn'], slope=cfg['slope'])
    dcgan_init(G)
    dcgan_init(D)
    ck = os.path.join(CKPTS, f'celeba_{name}.pt')
    trainer = GANTrainer(G, D, z_dim=cfg['z_dim'], noise='normal', optimizer='adam', lr=2e-4,
                         betas=(cfg['beta1'], 0.999), d_steps=cfg['d_steps'], real_label=cfg['real_label'],
                         ckpt_path=ck, sample_range=(-1, 1), seed=seed, device=device)
    hist = trainer.fit(make_loader(train, batch_size=128, seed=seed, num_workers=0),
                       make_loader(valid, batch_size=128, shuffle=False, num_workers=0, drop_last=False),
                       epochs=epochs, sample_every=epochs)
    print('Scoring: FID-5k ...')
    fid = compute_fid(trainer.G, valid.x, (0, 255), (-1, 1), n=n_fid, noise='normal', device=device)
    return _finish('celeba', name, owner, change, trainer, hist, fid, out_csv, ck, (-1, 1))


def results_table():
    """All saved runs (every member's) in one table, with the FID change vs the baseline of the same dataset."""
    files = sorted(glob.glob(os.path.join(RESULTS, '*.csv')))
    assert files, f'No results yet in {RESULTS}'
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df['fid_change'] = float('nan')
    for ds in df['dataset'].unique():
        base = df[(df['dataset'] == ds) & (df['run'] == 'baseline')]
        if len(base):
            sel = df['dataset'] == ds
            df.loc[sel, 'fid_change'] = (df.loc[sel, 'fid'] - base['fid'].iloc[0]).round(2)
    df['_order'] = df['dataset'].map({'mnist': 0, 'celeba': 1}) * 10 + (df['run'] != 'baseline')
    return df.sort_values(['_order', 'owner', 'run']).drop(columns='_order').reset_index(drop=True)


def results_markdown():
    """The results as markdown tables (one per dataset): paste them into docs/experiments.md."""
    df = results_table()
    lines = []
    for ds, title in (('mnist', 'MNIST · MLP GAN · 30 epochs'), ('celeba', 'CelebA 64×64 · DCGAN · 5 epochs')):
        d = df[df['dataset'] == ds]
        if d.empty:
            continue
        pz_head, pz_line = ('Parzen ↑ | ', '---|') if ds == 'mnist' else ('', '')
        lines += [f'### {title}', '',
                  f'| Run | Owner | What changed | FID-5k ↓ | vs baseline | {pz_head}D(x) | D(G(z)) | val D(x) |',
                  f'|---|---|---|---|---|{pz_line}---|---|---|']
        for _, r in d.iterrows():
            broke = pd.isna(r['fid'])           # NaN = the training blew up
            fid = 'broke (NaN)' if broke else f"{r['fid']:.1f}"
            if r['run'] == 'baseline' or broke:
                delta = '—'
            else:
                delta = 'no baseline yet' if pd.isna(r['fid_change']) else f"{r['fid_change']:+.1f}"
            if ds == 'mnist':
                pz = 'broke (NaN) | ' if pd.isna(r['parzen']) else f"{r['parzen']:.1f} ± {r['parzen_se']:.1f} | "
            else:
                pz = ''
            lines.append(f"| {r['run']} | {r['owner']} | {r['change']} | {fid} | {delta} | {pz}"
                         f"{r['d_real']:.2f} | {r['d_fake']:.2f} | {r['val_d_real']:.2f} |")
        lines.append('')
    text = '\n'.join(lines)
    print(text)
    return text


def plot_results(path=None):
    """FID of every run, one panel per dataset (lower = better; grey bar = baseline)."""
    df = results_table()
    sets = [d for d in ('mnist', 'celeba') if (df['dataset'] == d).any()]
    fig, axes = plt.subplots(1, len(sets), figsize=(6 * len(sets), 0.45 * df['dataset'].value_counts().max() + 1.5),
                             squeeze=False)
    for ax, ds in zip(axes[0], sets):
        d = df[df['dataset'] == ds]
        colors = ['#9c9c9c' if r == 'baseline' else '#257de0' for r in d['run']]
        ax.barh(d['run'], d['fid'].fillna(0), color=colors, height=0.6)
        for i, v in enumerate(d['fid']):
            if pd.isna(v):
                ax.text(2, i, 'training broke (NaN)', va='center', fontsize=9, color='#666666')
        ax.invert_yaxis()
        ax.set_xlabel('FID-5k (lower = better)')
        ax.set_title(f"{'MNIST' if ds == 'mnist' else 'CelebA'}: one change per run (grey = baseline)")
        ax.grid(axis='x', alpha=0.3)
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout()
    fig.savefig(path or os.path.join(FIGS, 'ablations_fid.png'), dpi=120, bbox_inches='tight')
    plt.show()
