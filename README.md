# 📱 Phone Screen Scratch Detector

Detect scratches on phone screens from a photo. A U-Net segmentation network finds scratch pixels, then each scratch gets a bounding box and a confidence score. You can use it from a web UI or the command line.

![Web UI](docs/app_screenshot.png)

## Results

Validation set: 65 held-out images (61 scratched, 4 clean) that the model never saw during training.

| Metric | Score |
|---|---|
| Dice (pixel overlap) | **0.893** |
| IoU (pixel overlap) | **0.810** |
| Image-level accuracy ("is this screen scratched?") | **65 / 65** |

Only 4 of the 65 validation images are clean screens, so the image-level score mostly reflects how well scratches are found. It says little about false-alarm rates.

![Demo](docs/demo.jpg)
<sub>Left: input · Middle: detected scratches with confidence · Right: per-pixel scratch probability</sub>

## Quick start

```bash
git clone https://github.com/MenjliAymen/PhoneDefectDetection.git
cd PhoneDefectDetection
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The repo includes a trained model (`models/scratch_unet.keras`), so you can run it right away.

### Web UI

```bash
python app.py
```

Open http://127.0.0.1:7860, then upload a photo or click one of the samples. Detection runs automatically.

**Cropping:** if the phone only fills part of the photo, click two opposite corners of the phone on the image. Detection then re-runs on just that area. **Use whole image** undoes the crop. The model works best when the screen fills most of the frame.

Under **Settings** you can adjust:

- **Sensitivity threshold**: lower finds fainter scratches but may add false alarms.
- **Minimum scratch size**: filters out tiny specks.
- **Contrast retry**: if nothing is found, the image is re-checked with boosted contrast.

Use `python app.py --share` to get a temporary public link.

### Command line

```bash
python predict.py samples/scratched_1.jpg
python predict.py path/to/folder --out results --threshold 0.4
```

```
scratched_1.jpg: 5 scratch(es), top confidence 99%
clean_1.jpg: no scratches
```

Annotated images are saved to `results/`. Each defect's box, confidence and area are written to `results/results.json`.

## How it works

1. **Segmentation**: the photo is resized to 384×384 and passed through a U-Net (4 levels, batch norm, ~1.9M parameters). The output is a per-pixel scratch probability.
2. **Region extraction**: pixels above the threshold are grouped into connected regions. Nearby fragments of the same scratch are merged, and tiny regions are discarded.
3. **Scoring**: each region's confidence is the mean probability of its pixels. Boxes are scaled back to the original image size.

### Training details

- **Loss:** binary cross-entropy + Dice. Scratches cover only ~0.5% of pixels, so plain cross-entropy rewards predicting "no scratch" everywhere. Dice loss prevents that.
- **Mask downscaling:** scratches are 3–5 px wide in the full-HD photos. Ordinary resizing to 384 px wipes out most of them. Masks are downscaled with area interpolation and then thresholded, so thin lines survive.
- **Augmentation:** random flips plus brightness and contrast jitter.
- **Schedule:** Adam (lr 1e-3), learning rate halved when progress plateaus, and only the best checkpoint (by validation Dice) is kept.

![Training curves](docs/training_curves.png)

## Train your own model

Put the photos in `Images/image/` and the masks in `Images/mask/`. Each mask must have the same file name as its photo (the extension can differ). Mark scratches as **yellow strokes on a black background**.

To make a mask, paint over the scratches in bright yellow on a copy of the photo, then run:

```bash
python tools/make_mask.py annotated.png Images/mask/photo_name.jpg
```

Then train:

```bash
python train.py                      # defaults: 384px, 60 epochs, batch 8
python train.py --size 512 --epochs 80 --batch-size 4
```

Outputs go to `models/`: the model, a metrics JSON, a history CSV and a training-curves plot. The first run caches the preprocessed dataset in `cache/` so later runs start faster. On a laptop CPU, one epoch takes about 2 minutes.

To regenerate the demo figure, run `python tools/make_demo.py`.

## Project structure

```
├── app.py                  # Gradio web UI
├── predict.py              # command-line inference
├── train.py                # training script
├── phone_defect/
│   ├── data.py             # image/mask loading, mask conversion, resizing
│   ├── model.py            # U-Net, Dice + BCE loss, metrics
│   └── inference.py        # detector, region extraction, visualisation
├── tools/
│   ├── make_mask.py        # yellow annotation → training mask
│   └── make_demo.py        # builds docs/demo.jpg
├── models/                 # trained model + training report
├── samples/                # example images (from the validation set)
└── docs/                   # README images
```

## Limitations

- Most training photos show the same phone model under the same lighting. Accuracy drops on very different phones, backgrounds or lighting, and on shattered screens with dense crack networks. Adding varied annotated photos and retraining is the best way to improve it.
- The model detects **scratches** only. Other defects such as oil stains, dead pixels or dents aren't labelled in the training data.
- Strong reflections and screen edges can occasionally produce false detections. Raising the threshold or the minimum size usually removes them.

## License

[MIT](LICENSE)
