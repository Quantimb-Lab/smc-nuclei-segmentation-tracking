# smc-pipeline

Nuclear segmentation and tracking for bright-field time-lapse microscopy.

## Install

```bash
pip install -e ".[segment,dev]"
```

## Model

The segmentation model uses a SAM ViT-B image encoder with feature taps at
blocks 3, 6, 9 and 12, and a lightweight convolutional decoder with skip
connections. It returns full-resolution binary segmentation logits.

## Weights

[Model weights](https://drive.google.com/file/d/1oes2CkpzGG3T_5l6c4Eqm3U8Kpk6sFLe/view?usp=sharing)

## Training

Prepare a CSV with `image,mask,split` columns. Paths are relative to the CSV;
use `train` and `validation` splits, and optionally `test`. Test images are
excluded from optimization and checkpoint selection.

```bash
smc-pipeline train --manifest data/splits.csv --pretrained-sam encoder.pth \
                   --config configs/default.json --output runs/model --device cuda:0
```

The default configuration uses 25 frozen-encoder epochs followed by 15
unfrozen epochs, batch size 8, binary cross-entropy and image-only artifact
augmentation. Training saves `best.pth`, `last.pth`, `loss.csv` and `run.json`.

## Segmentation

```bash
smc-pipeline segment --input data/images --output output/json --weights model.pth
```

Images are normalized using ImageNet mean/std. Predictions are thresholded at
0.5 and components smaller than 80 pixels are removed. One JSON per image
stores nuclear positions, outlines and shape measurements (area, perimeter,
longest and equivalent diameter, circularity, solidity).

## Tracking

```bash
smc-pipeline track --json-dir output/json --prefix field_1 --output output/tracks.csv
```

JSON filenames must follow `<prefix>_<frame>.json`. The tracker links nuclei
within 16 pixels using centroid distance, relative area/perimeter differences,
Hu moments and circularity. Tracks end after two consecutive missed frames.
Settings are in `TrackerConfig`; coordinates remain in pixels.

## Data

Imaging exports are indexed on the lab server at
`/local/data0/data/SMC_imaging_data/`, with a README and acquisition crosswalk
to the original exports.

## Tests

```bash
pytest -q
```

## License

MIT
