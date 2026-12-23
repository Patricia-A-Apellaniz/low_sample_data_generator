#!/usr/bin/env python
"""Small CPU-only checks; never read bundled datasets or model checkpoints."""
import os
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)
os.environ.setdefault('MPLBACKEND', 'Agg')
os.environ.setdefault('OMP_NUM_THREADS', '1')
sys.path.insert(0, str(ROOT))
files = [p for p in ROOT.rglob('*.py') if not any(
    part.startswith('.') or part in ('venv', '__pycache__') for part in p.relative_to(ROOT).parts)]
for path in files:
    compile(path.read_bytes(), str(path), 'exec')
print(f'Syntax: {len(files)} Python scripts')
if '--syntax-only' in sys.argv:
    raise SystemExit(0)

import numpy as np
import torch

np.random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(1)
import main
from gen_model.base_model.vae_model import VariationalAutoencoder
params = dict(input_dim=2, feat_distributions=[('gaussian', 2)] * 2,
              hidden_size=8, latent_dim=2, dropout_prop=0.0, early_stop=False,
              time_dist=('weibull', 2), max_t=10.0)
x = torch.randn(8, 2)
model = VariationalAutoencoder(params)
out = model(x)
assert out['z'].shape == (8, 2)
assert torch.isfinite(out['cov_params']).all()
loss = model.latent_space.kl_loss(out['latent_params']) + model.rec_loss(
    out['cov_params'], x, torch.ones_like(x))

assert torch.isfinite(loss)
loss.backward()
assert any(p.grad is not None for p in model.parameters())
print('Synthetic model forward, loss and backward: PASS')

# Exercise the real model save/load methods with a synthetic checkpoint.
import tempfile
with tempfile.TemporaryDirectory() as checkpoint_dir:
    checkpoint = Path(checkpoint_dir) / 'weights.pt'
    model.save(checkpoint)
    restored = type(model)(params)
    restored.load(checkpoint)
    for key, tensor in model.state_dict().items():
        torch.testing.assert_close(restored.state_dict()[key], tensor, rtol=0, atol=0)
print('Restricted weights-only checkpoint round-trip: PASS')


sys.path.insert(0, str(ROOT / 'data'))
import preprocess_data
import pandas as pd
from data_manager import DataManager
df = pd.DataFrame({'x': np.arange(8), 'label': np.arange(8) % 2})
dm = DataManager('fixture', df.copy(), df.copy())
assert set(dm.get_metadata().columns) == set(df.columns)
print('SDV metadata on synthetic fixture: PASS')

# Tiny real SDV fit/sample operations (not paper training runs).
from sdv.single_table import CTGANSynthesizer, TVAESynthesizer
for cls in (CTGANSynthesizer, TVAESynthesizer):
    kwargs = {'epochs': 1, 'batch_size': 20, 'cuda': False}
    if cls is CTGANSynthesizer:
        kwargs.update(generator_dim=(8,), discriminator_dim=(8,), embedding_dim=4, pac=2)
    else:
        kwargs.update(compress_dims=(8,), decompress_dims=(8,), embedding_dim=4)
    synth = cls(dm.metadata, **kwargs)
    synth.fit(df)
    samples = synth.sample(num_rows=4)
    assert samples.shape == (4, 2)
    assert list(samples.columns) == list(df.columns)
print('CTGAN and TVAE synthetic fit/sample: PASS')
