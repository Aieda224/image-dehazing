# Image Dehazing / Desmoking Project

4th semester team project: removing synthetic smoke/haze from images using
deep learning. Includes a synthetic smoke-dataset generator and two model
approaches that were tried during the project.

## Structure

```
dehazing-project/
├── unet/            # UNet-based approach
│   ├── model.py       # UNet architecture
│   ├── dataset.py     # SmokeDataset loader (OpenCV-based)
│   ├── train.py       # training script
│   ├── test.py        # evaluation script (PSNR/SSIM)
│   ├── utils.py        # metrics helper
│   └── smokegen.py      # synthetic smoke dataset generator
│
└── desmoke_cnn/      # Simple CNN-based approach
    ├── model.py       # DesmokeCNN architecture
    ├── dataset.py      # SmokeDataset loader (PIL-based)
    ├── train.py         # training script
    ├── test.py          # evaluation script (PSNR/SSIM)
    ├── metrics.py         # metrics helper
    └── smoke_generator.py  # synthetic smoke dataset generator
```

Both versions are complete and runnable independently.

## Setup

```bash
pip install -r requirements.txt
```

## Usage

Each folder is self-contained. From inside `unet/` or `desmoke_cnn/`:

```bash
# 1. Generate a synthetic smoke dataset from clean images
python smokegen.py          # (unet)
python smoke_generator.py   # (desmoke_cnn)

# 2. Train
python train.py

# 3. Evaluate
python test.py
```

Expected data layout:

```
data/
├── train/
│   ├── clean/
│   └── smoke/
└── test/
    ├── clean/
    └── smoke/
```
