"""Web UI for phone screen scratch detection.

Run:
    python app.py            # then open http://127.0.0.1:7860
    python app.py --share    # also create a temporary public link
"""
import argparse
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import gradio as gr

from phone_defect.data import IMAGE_EXTS
from phone_defect.inference import ScratchDetector, draw_result, probability_heatmap

MODEL_PATH = Path("models/scratch_unet.keras")
SAMPLES = Path("samples")

detector = None


def get_detector():
    global detector
    if detector is None:
        if not MODEL_PATH.exists():
            raise gr.Error(f"Model not found at {MODEL_PATH}. Train one with `python train.py`.")
        detector = ScratchDetector(MODEL_PATH)
    return detector


def analyze(image, threshold, min_area, contrast_fallback, show_boxes):
    if image is None:
        raise gr.Error("Upload a photo of a phone screen first.")
    det = get_detector()
    det.threshold, det.min_area, det.contrast_fallback = threshold, int(min_area), contrast_fallback
    result = det.detect(image)

    if result.has_defects:
        verdict = f"## ⚠️ {len(result.defects)} scratch{'es' if len(result.defects) > 1 else ''} detected"
        verdict += f"\nHighest confidence: **{result.defects[0].confidence:.0%}**"
    else:
        verdict = "## ✅ No scratches detected"
    if result.used_contrast_boost:
        verdict += "\n\n_Found after boosting image contrast; faint scratches may be less certain._"

    rows = [[i, f"{d.confidence:.0%}", f"({d.x}, {d.y})", f"{d.width} × {d.height}", d.area_px]
            for i, d in enumerate(result.defects, 1)]
    return (draw_result(image, result, threshold, show_boxes), probability_heatmap(result),
            verdict, rows)


def build_ui():
    examples = sorted(str(p) for p in SAMPLES.glob("*") if p.suffix.lower() in IMAGE_EXTS)

    with gr.Blocks(title="Phone Screen Scratch Detector") as demo:
        gr.Markdown(
            "# 📱 Phone Screen Scratch Detector\n"
            "Upload a photo of a phone screen. A U-Net segmentation model highlights scratches "
            "pixel by pixel and boxes each one with a confidence score."
        )
        with gr.Row():
            with gr.Column(scale=1):
                image = gr.Image(label="Phone photo", type="numpy", height=360)
                with gr.Accordion("Settings", open=False):
                    threshold = gr.Slider(0.1, 0.9, 0.5, step=0.05, label="Sensitivity threshold",
                                          info="Lower finds fainter scratches but may add false alarms")
                    min_area = gr.Slider(1, 100, 15, step=1, label="Minimum scratch size",
                                         info="Ignore detections smaller than this")
                    contrast = gr.Checkbox(True, label="Retry with higher contrast if nothing is found")
                    boxes = gr.Checkbox(True, label="Draw bounding boxes")
                run = gr.Button("Detect scratches", variant="primary")
                if examples:
                    gr.Examples(examples, inputs=image, label="Try a sample")
            with gr.Column(scale=1):
                verdict = gr.Markdown()
                with gr.Tabs():
                    with gr.Tab("Detections"):
                        annotated = gr.Image(label="Detected scratches", height=360)
                    with gr.Tab("Probability heatmap"):
                        heatmap = gr.Image(label="Scratch probability", height=360)
                table = gr.Dataframe(headers=["#", "Confidence", "Position (x, y)", "Size (w × h)", "Area (px)"],
                                     label="Scratches", interactive=False)

        inputs = [image, threshold, min_area, contrast, boxes]
        outputs = [annotated, heatmap, verdict, table]
        run.click(analyze, inputs, outputs)
        image.upload(analyze, inputs, outputs)
    return demo


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Launch the scratch detection web UI")
    parser.add_argument("--share", action="store_true", help="create a temporary public link")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_ui().launch(share=args.share, server_port=args.port, theme=gr.themes.Soft())
