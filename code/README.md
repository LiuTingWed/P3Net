# Code

This directory contains the core P3Net research code:

- `train_*.py`: training entry points for ACDC, Prostate, LA, NIH, and baseline settings.
- `test_*.py`: evaluation and prediction scripts.
- `dataloaders/`: dataset loaders and preprocessing helpers.
- `networks/`: segmentation backbones and model factories.
- `utils/`: losses, metrics, ramps, and helper utilities.
- `configs/`: Swin Transformer configuration.
- `benchmark_*.py`: optional overhead and epoch-time benchmark helpers.

Run scripts from this directory unless a command says otherwise:

```bash
cd code
python train_acdc.py --root_path ../data/ACDC
```

Large datasets, checkpoints, logs, and generated predictions should stay outside Git. The root `.gitignore` excludes the usual output directories and model weight formats.
