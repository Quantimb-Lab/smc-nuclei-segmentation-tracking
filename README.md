# smc-pipeline

Bright-field nuclear segmentation and frame-to-frame tracking for time-lapse imaging of
vascular smooth muscle cells (VSMCs). Code accompanying the SMC manuscript.

![Pipeline overview](docs/SMC_method_overview.png)

## Pipeline

1. **Segment** (`smc-pipeline segment`): bright-field TIFFs are normalised (ImageNet mean/std),
   passed through the segmentation network, thresholded (default 0.5), and connected components
   smaller than 80 px are removed. One JSON per image stores, for every detected nucleus, its
   centroid, area, bounding box, equivalent diameter, perimeter, solidity,
   circularity (`roundness`, 4πA/P²) and outline.
2. **Track** (`smc-pipeline track`): nuclei are linked across frames of one well/field and
   written to a tidy CSV (`track_id, frame, x, y, area, perimeter, roundness`).

### Tracking details

For each active track, candidates in the next frame within a search radius of the last known
centroid (default **16 px**, about 26 µm at 1.61 µm/pixel, chosen to exceed the expected
frame-to-frame nuclear displacement while limiting candidates in dense fields) are scored; the lowest score among
unclaimed candidates is linked (greedy, tracks processed in creation order). Unmatched
detections start new tracks; a track ends after **2** consecutive missed frames.

```
score = 0.3·d_centroid + 1.0·d_area + 1.0·d_Hu + 0.3·d_perimeter + 0.3·d_circularity
```

`d_centroid` is Euclidean distance in pixels; `d_area` and `d_perimeter` are differences
relative to the previous detection; `d_Hu` is the Euclidean distance between the 7-element
Hu-moment vectors of the outlines; `d_circularity` is the absolute difference in circularity
(`roundness`).
Features are not normalised. There is no explicit handling of division, death, field
entry/exit, merges or splits: such events appear as track ends and new track starts. No
minimum track length is applied; filter the CSV downstream. All parameters live in
`TrackerConfig` (`src/smc_pipeline/tracking.py`).

## Model architectures and manuscript consistency

The default `sam_vit_b` architecture uses Meta's actual 12-block SAM ViT-B image
encoder, taps layers 3, 6, 9 and 12, and uses a lightweight convolutional decoder
with a spatial feature pyramid, skip connections and full-resolution binary logits.
ImageNet normalisation is applied once. SAM's prompt encoder and original mask
decoder are not used. The upstream SAM dependency is pinned to a source commit.

This is a new implementation of the architecture described in the manuscript.
It does **not** establish that this architecture produced previously reported
results. The original `DummySAMEncoder` / convolutional network is preserved as
`legacy_conv`, with identical state-dict names. Its 3.8 MB checkpoint cannot be
loaded as SAM ViT-B. Do not relabel old weights or attach old performance numbers
to this new architecture. A matching trained checkpoint and evaluation run are
required before claiming that code, weights and results describe the same model.

## Install

```bash
pip install -e .            # tracking only
pip install -e ".[segment]" # original convolutional architecture
pip install -e ".[sam]"     # actual SAM ViT-B architecture and training
```

## Usage

```bash
smc-pipeline segment --input path/to/tifs --output out/json --weights runs/sam/best.pth
# Evaluate an original convolutional checkpoint explicitly:
smc-pipeline segment --architecture legacy_conv --input path/to/tifs \
                    --output out/legacy_json --weights sam_segmentation_model.pth
smc-pipeline track --json-dir out/json --prefix "A1_03_1_24_Bright Field-High Contrast" \
                   --output out/A1_tracks.csv
```

Per-frame JSON files must be named `<prefix>_<frame>.json` (e.g. `…_001.json`), which is how
the segmentation step names them when images are exported as `<prefix>_<frame>.tif`.
Pixel size and frame interval are not applied by the code; convert pixel units to µm using
your acquisition metadata.

## Training and reproducibility

Training code is included in `src/smc_pipeline/train.py`; the configuration is
`configs/sam_vit_b.json`. It specifies 25 frozen-encoder epochs followed by 15
unfrozen epochs, batch size 8, 32 workers, binary cross-entropy with logits and
image-only artifact augmentation (probability 0.4, transparency 0.3–0.7).
Decoder width, learning rates, seed and the detailed decoder reassembly are new
implementation choices; the manuscript does not uniquely specify these details.

Supply an explicit CSV containing `image,mask,split`, with paths relative to the
CSV and splits `train`, `validation`, and `test`. Training/validation masks are
pseudo-labels; the 30 held-out `test` images use independent manual masks. The
loader rejects cross-split identical images. The test split is never used for
training or model selection. Choose independent fields/wells for splitting where
possible; do not infer a historical split from this new manifest.

```bash
smc-pipeline train --manifest data/splits.csv --pretrained-sam sam_vit_b_01ec64.pth \
                   --config configs/sam_vit_b.json --output runs/sam --device cuda:0
```

An original Meta SAM ViT-B foundation checkpoint is needed to initialise training.
The command produces `best.pth`, `last.pth`, measured losses in `loss.csv`, and
`run.json` with the configuration, explicit split records, input/checkpoint SHA256
hashes and source revision. Checkpoints identify their architecture and include
the encoder and decoder weights. Actual measured results must be regenerated;
the reported loss of 0.22 and Dice of 0.87 are not assumed by the code.

## Release contents

- **Trained study weights and imaging data are not included.** The new SAM
  implementation has not yet been linked to a verified study checkpoint or
  rerun of the reported evaluations. Including training code does not make a
  trained checkpoint available. The response letter and Data Availability text
  must state the actual release contents until weights are deposited.
- Training pseudo-masks (Otsu + adaptive thresholding) are supplied separately.
- Historical convolutional code is in `src/smc_pipeline/legacy_model.py`;
  current SAM architecture code is in `src/smc_pipeline/model.py`.

## Tests

```bash
pip install -e ".[dev]" && pytest
```

## License

MIT
