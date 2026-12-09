# Dataset

The dataset images are not stored in this repository because of their size (~107 MB).
Download them into this folder from the repository root:

```bash
python -m pip install gdown
python -m gdown --folder "https://drive.google.com/drive/folders/1Jp_nGoG2EEFBWZ1fMJTdEDb9Kz5BJzCa" -O project/dataset
```

Expected contents after download:

```
project/dataset/
├── 0000.json
├── FG_00.png
├── Mask_00_00.bmp
├── BG_00.png
├── BG_00_TestImage.png
├── BG_00_TestImage2.png
├── BG_00_TestImage3.png
└── TestCase2/
    ├── 0000.json
    ├── FG_00.png
    ├── Mask_00_00.bmp
    └── BG_00.png
```

See [../README.md](../README.md) for what each file is.
