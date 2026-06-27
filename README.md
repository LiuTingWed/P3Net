# P3Net

Official implementation of **P3Net: Progressive and periodic perturbation for semi-supervised medical image segmentation**. BSPC 2026.

P3Net is built on the Mean Teacher paradigm and improves unlabeled-data supervision with two training-time components:

- **P3M**: a pseudo-label guided perturbation/mixing strategy that compares clean and perturbed teacher predictions, selects informative pseudo labels, and mixes reliable pseudo supervision into training.
- **BFL**: Boundary-Focused Loss, a boundary-aware CE/Dice objective that emphasizes difficult local boundary regions around perturbation boxes.

Both P3M and BFL are used only during training. The deployed inference model is the segmentation backbone itself, so P3Net introduces no extra inference-time parameters or computation over the backbone.

This cleaned GitHub version keeps the core code and lightweight metadata only. Datasets, checkpoints, prediction dumps, TensorBoard logs, and large experiment outputs are intentionally excluded from Git.

## Overview

![P3Net framework overview](assets/p3net_overview.png)

The training workflow follows a student-teacher semi-supervised setup:

1. A student segmentation network is trained with labeled samples using CE + Dice supervision.
2. An EMA teacher predicts pseudo labels for unlabeled samples.
3. Teacher predictions under clean and noisy inputs are compared to identify informative pseudo-label regions.
4. P3M constructs mixed supervision for unlabeled samples through crop/region perturbation.
5. BFL gives extra emphasis to boundary bands around the mixed regions and weights locally heterogeneous predictions more strongly.
6. The EMA teacher is updated from the student after each iteration.

In code, the main P3Net training scripts are:

- `code/train_acdc.py`: ACDC 2D semi-supervised training.
- `code/train_Prostate_10.py`: Decathlon Prostate 2D semi-supervised training.
- `code/train_LA.py`: LA 3D semi-supervised training.
- `code/train_NIH.py`: NIH/Pancreas 3D semi-supervised training.

Useful baselines and utilities:

- `code/train_baseline.py`: Mean Teacher baseline for ACDC-style 2D data.
- `code/train_fully_supervised_2D.py`: fully supervised 2D baseline.
- `code/train_mcf.py`: MCF-style 3D comparison baseline.
- `code/benchmark_*.py`: optional training-overhead benchmark utilities.
- `code/utils/losses.py`: loss functions, including `BoundaryFocusedLoss`.
- `code/networks/`: 2D/3D segmentation backbones and factories.

## Repository Layout

```text
P3Net/
|-- README.md
|-- requirements.txt
|-- assets/
|   `-- p3net_overview.png
`-- code/
    |-- README.md
    |-- train_acdc.py
    |-- train_Prostate_10.py
    |-- train_LA.py
    |-- train_NIH.py
    |-- train_baseline.py
    |-- train_fully_supervised_2D.py
    |-- test_2D_fully.py
    |-- test_2D_Prostate.py
    |-- test_3D.py
    |-- val_2D.py
    |-- val_3D.py
    |-- dataloaders/
    |-- networks/
    |-- utils/
    |-- configs/
    `-- pretrained_ckpt/
```

## Environment

Create one project-level environment and install the verified dependency stack from `requirements.txt`.

```bash
conda create -n p3net python=3.11 -y
conda activate p3net

pip install -r requirements.txt
```

The released requirements file pins the PyTorch stack used for this cleaned code release:

```text
Python 3.11.5
torch 2.4.1+cu121
torchvision 0.19.1+cu121
CUDA 12.1 PyTorch wheels
```

Notes:

- The original working code was developed around PyTorch, TensorBoardX, SimpleITK, MedPy, nibabel, scikit-image, timm, and efficientnet-pytorch.
- If your server cannot use CUDA 12.1 wheels, replace the first three PyTorch-related lines in `requirements.txt` with the matching install command from the official PyTorch selector.

## Data Preparation

Datasets are not included in this repository. Place processed data under `data/` at the repository root, or pass `--root_path` explicitly.

Please download each dataset from its official source and follow the original license, access policy, and citation requirements. This repository only references public dataset pages and does not redistribute medical data.

### Dataset Sources and Citations

| Dataset used here | Official source | Recommended citation / note |
|---|---|---|
| ACDC | [Automated Cardiac Diagnosis Challenge](https://www.creatis.insa-lyon.fr/Challenge/acdc/) | Bernard et al., "Deep Learning Techniques for Automatic MRI Cardiac Multi-structures Segmentation and Diagnosis: Is the Problem Solved?", IEEE TMI 2018. DOI: `10.1109/TMI.2018.2837502`. |
| Decathlon Prostate | [Medical Segmentation Decathlon](http://medicaldecathlon.com/), mirrored by [AWS Open Data](https://registry.opendata.aws/msd/) | Use Task05_Prostate. The AWS Open Data registry lists MSD under `CC-BY-SA 4.0` and recommends citing the MSD dataset access source/date and the MSD publication. |
| LA | [2018 Atria Segmentation Challenge](https://www.cardiacatlas.org/atriaseg2018-challenge/) | Xiong et al., "A Global Benchmark of Algorithms for Segmenting the Left Atrium from Late Gadolinium-Enhanced Cardiac Magnetic Resonance Imaging", Medical Image Analysis 2021. |
| NIH / Pancreas | [Pancreas-CT, The Cancer Imaging Archive](https://www.cancerimagingarchive.net/collection/pancreas-ct/) | Roth et al., "Data From Pancreas-CT", TCIA 2016. DOI: `10.7937/K9/TCIA.2016.tNB1kqBU`. Also commonly cite Roth et al., "DeepOrgan", MICCAI 2015. |

Expected high-level layout:

```text
P3Net/
|-- code/
`-- data/
    |-- ACDC/
    |-- Decathlon_Prostate/
    |-- 2018LA_Seg_Training Set/
    `-- NIH/
```

### ACDC

`code/dataloaders/dataset.py` expects ACDC-style HDF5 files and split lists:

```text
data/ACDC/
|-- train_slices.list
|-- val.list
|-- test.list
|-- data/
|   |-- slices/
|   |   `-- <slice_id>.h5
|   `-- <case_id>.h5
```

Each `.h5` file should contain:

```text
image
label
```

### Decathlon Prostate

The prostate loader expects PNG images/masks:

```text
data/Decathlon_Prostate/
|-- train.txt
|-- test.txt
|-- train/
|   |-- img/
|   `-- gt/
`-- val/
    |-- img/
    `-- gt/
```

### LA

The LA loader expects case folders containing `mri_norm2.h5`:

```text
data/2018LA_Seg_Training Set/
|-- train.list
|-- test.list
`-- data/
    `-- <case_id>/
        `-- mri_norm2.h5
```

### NIH / Pancreas

The NIH/Pancreas loader expects HDF5 files listed by `train.txt` and `test.txt`:

```text
data/NIH/
|-- train.txt
|-- test.txt
`-- data/
    `-- <case_file>.h5
```

Each `.h5` file should contain:

```text
image
label
```

## Pretrained Weights

Large model files are ignored by Git.

For Swin/ViT-style experiments, download the Swin-Tiny pretrained checkpoint and place it at:

```text
code/pretrained_ckpt/swin_tiny_patch4_window7_224.pth
```

The original download note is kept in:

```text
code/pretrained_ckpt/readme.txt
```

Training outputs and checkpoints are saved under `model/`, which is ignored by Git:

```text
model/<dataset>/<experiment>/<model>_labeled_bs<labeled_bs>_bs<batch_size>/<timestamp>/
```

## Training

Run training commands from the `code` directory.

Most P3Net scripts run two stages sequentially: `train(...)` followed by `train_1(...)`. The first stage trains the teacher/student setup and saves checkpoints; the second stage reloads the best checkpoint and continues training with the P3M/BFL mixed supervision.

### ACDC

Default setting: 2D U-Net, 4 classes, crop size `256 x 256`, batch size 16, labeled batch size 8.

```bash
cd code
python train_acdc.py \
  --root_path ../data/ACDC \
  --exp ACDC/P3Net \
  --model unet \
  --labeled_num 3 \
  --labeled_bs 8 \
  --batch_size 16 \
  --max_iterations 30000
```

### Decathlon Prostate

Default setting: 2D U-Net, 3 classes, crop size `400 x 400`, batch size 16, labeled batch size 8.

```bash
cd code
python train_Prostate_10.py \
  --root_path ../data/Decathlon_Prostate \
  --exp Prostate/P3Net \
  --model unet \
  --labeled_num 12 \
  --labeled_bs 8 \
  --batch_size 16 \
  --max_iterations 30000
```

### LA

Default setting: 3D U-Net, 2 classes, crop size `112 x 112 x 80`, batch size 4, labeled batch size 2.

```bash
cd code
python train_LA.py \
  --root_path "../data/2018LA_Seg_Training Set" \
  --exp LA/P3Net \
  --model unet_3D \
  --labeled_num 8 \
  --labeled_bs 2 \
  --batch_size 4 \
  --max_iterations 30000
```

### NIH / Pancreas

Default setting: 3D U-Net, 2 classes, crop size `96 x 96 x 96`, batch size 4, labeled batch size 2.

```bash
cd code
python train_NIH.py \
  --root_path ../data/NIH \
  --exp NIH/P3Net \
  --model unet_3D \
  --labeled_num 3 \
  --labeled_bs 2 \
  --batch_size 4 \
  --max_iterations 30000
```

To reproduce a V-Net style 3D setting, pass:

```bash
--model vnet
```

## Testing

Run evaluation scripts from `code`.

ACDC:

```bash
cd code
python test_2D_fully.py \
  --root_path ../data/ACDC \
  --exp ACDC/P3Net \
  --model unet \
  --labeled_num 3 \
  --checkpoint "../model/ACDC/P3Net_3_labeled/unet_labeled_bs8_bs16/<timestamp>/unet_best_model.pth"
```

Decathlon Prostate:

```bash
cd code
python test_2D_Prostate.py \
  --root_path ../data/Decathlon_Prostate \
  --exp Prostate/P3Net \
  --model unet \
  --labeled_num 12 \
  --checkpoint "../model/Prostate/P3Net_12_labeled/unet_labeled_bs8_bs16/<timestamp>/unet_best_model.pth"
```

LA:

```bash
cd code
python test_3D.py \
  --root_path "../data/2018LA_Seg_Training Set" \
  --exp LA/P3Net \
  --model unet_3D \
  --checkpoint "../model/LA/P3Net_8_labeled/unet_3D_labeled_bs2_bs4/<timestamp>/unet_3D_best_model.pth"
```

Important:

- The paths above are examples; pass the actual checkpoint produced by your training run via `--checkpoint`.
- If `--checkpoint` is omitted, the main testing scripts look for `<snapshot>/<model>_best_model.pth`.
- Predictions and logs should remain outside Git.

## Citation

If this repository is useful for your research, please cite:

```bibtex
@article{LIU2026110886,
  title = {P3Net: Progressive and periodic perturbation for semi-supervised medical image segmentation},
  journal = {Biomedical Signal Processing and Control},
  volume = {126},
  pages = {110886},
  year = {2026},
  doi = {https://doi.org/10.1016/j.bspc.2026.110886},
  url = {https://www.sciencedirect.com/science/article/pii/S1746809426014400},
  author = {Tingwei Liu and Zhenyan Yao and Miao Zhang and Wei Ji and Jingjing Li and Yongri Piao}
}
```
