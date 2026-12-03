<div align="center">

# OCT Choroid Toolkit

**From annotated OCT images to measured boundaries.**

Crop scans, inspect annotations, locate the fovea and export choroidal thickness.

Python 3.10+ &nbsp; / &nbsp; Local processing &nbsp; / &nbsp; MIT

</div>

---

## Workflow

`Crop` → `Annotate in Labelme` → `Locate fovea` → `Measure` → `CSV`

| Command | Purpose |
| :-- | :-- |
| `crop` | Extract the right-hand B-scan from composite exports |
| `overlay` | Preview three annotated boundaries on the source image |
| `fovea` | Estimate the foveal position and save diagnostic overlays |
| `measure` | Export pixel and micrometer thickness at selected positions |
| `train` / `infer` | Experimental U-Net boundary training and ensemble inference |

## Install

```bash
git clone https://github.com/oldjie/oct-choroid-toolkit.git
cd oct-choroid-toolkit
python -m pip install .
```

For training and inference: `python -m pip install ".[ml]"`.

## Use

Supply your own local images and annotations. Images and Labelme JSON files must
have matching stems. Boundary labels are `1` / `BM`, `2` / `MID`, and `3` / `CSI`.
MID is the internal medium/large-vessel interface. Draw one polyline per boundary;
curves are interpolated by column and extended with endpoint values at the margins.

```bash
oct-choroid crop --images /path/to/composite-scans --output /path/to/cropped
oct-choroid overlay --images /path/to/scans --labels /path/to/labels --output /path/to/overlays
oct-choroid fovea --images /path/to/scans --output /path/to/fovea
oct-choroid measure --labels /path/to/labels --fovea-csv /path/to/fovea/fovea_points.csv --output /path/to/thickness.csv
```

Foveal coordinates can be reviewed or edited in the generated CSV (`name,x,y`)
before measurement. Thickness is the **vertical separation** between boundaries.
CSV output distinguishes `_px` and `_um`; inference curve exports use pixels only.

## Defaults and calibration

| Setting | Default | Override |
| :-- | :-- | :-- |
| Crop split | Column 496 | `--split-column` |
| Fovea search | Central 43%-57% | `--search-range LEFT RIGHT` |
| Annotation dimensions | JSON metadata, falling back to 512 x 496 | `--width`, `--height` for missing metadata |
| Scan height | 2000 micrometers | `--scan-height-um` |
| Measurement points | Left edge, fovea - width/4, fovea, fovea + width/4, right edge | `--columns` or `--offsets-um` |

Legacy points are labeled D, B, A, C, E and clipped to the image margins.
Explicit positions outside the image are rejected. Verify physical calibration
for every export format; defaults are a preset, not device-independent calibration.
`--scan-width-um` describes the full raster width; the horizontal scale is width
in micrometers divided by the number of image columns. No ocular magnification
correction is applied.

```bash
oct-choroid measure --labels /path/to/labels --fovea-csv /path/to/fovea_points.csv --output /path/to/thickness.csv --scan-height-um 2000 --scan-width-um 6000 --offsets-um=-1500,0,1500
```

## Experimental models

```bash
oct-choroid train --images /path/to/images --labels /path/to/labels --output /path/to/checkpoints
oct-choroid infer --images /path/to/images --models /path/to/checkpoint.pth --output /path/to/predictions
```

The U-Net predicts three boundary heatmaps at 768 x 512 resolution. Training uses
BCE/Dice loss, augmentation and five image-level folds by default. Keep related
subjects, eyes and repeated scans in separate evaluation groups before drawing
conclusions from validation results. Fovea detection is a central-region image
heuristic; inspect its overlays, particularly for off-center or abnormal scans.

## Scope

Source code only. No images, annotations, datasets, measurement results or model
weights are distributed. All processing runs locally. This toolkit has no
clinically validated accuracy claim. OCTA perfusion analysis is not implemented.

## Development

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
```

Tests construct temporary synthetic inputs at runtime; no sample data is bundled.
