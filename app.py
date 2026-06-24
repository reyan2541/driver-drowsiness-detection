"""
Gradio app — Driver Drowsiness Detection (Technical Dashboard UI)
"""

import json
import os
import sys
from pathlib import Path

import cv2
import gradio as gr
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from src.alert_sound import AlertSoundManager, ensure_alert_sound, get_loop_alert_html
from src.config import CLASS_NAMES, METRICS_PATH, MODEL_PATH
from src.predict import DrowsinessPredictor
from src.ui_components import (
    CUSTOM_CSS,
    build_header_html,
    build_tab_intro,
    format_detection_panel,
)

_predictor = None
_webcam_alerts = AlertSoundManager(enabled=True)
_image_alerts = AlertSoundManager(enabled=True)

ensure_alert_sound()
get_loop_alert_html()

_launch_theme = gr.themes.Base(
    primary_hue="cyan",
    secondary_hue="slate",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"],
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "monospace"],
).set(
    body_background_fill="#0a0e17",
    block_background_fill="rgba(15, 23, 42, 0.85)",
    block_border_width="1px",
    button_primary_background_fill="linear-gradient(135deg, #0891b2, #06b6d4)",
    button_primary_text_color="#fff",
)

# Gradio 5 (HF Spaces): css/theme on Blocks. Gradio 6 (local): css/theme on launch().
_GRADIO_MAJOR = int(gr.__version__.split(".")[0])


def _skip_output():
    skip = getattr(gr, "skip", None)
    if skip is not None:
        return skip()
    return gr.update()


def _blocks_kwargs() -> dict:
    kwargs = {"title": "Driver Drowsiness Detection"}
    if _GRADIO_MAJOR < 6:
        kwargs["css"] = CUSTOM_CSS
        kwargs["theme"] = _launch_theme
    return kwargs


def _launch_kwargs() -> dict:
    kwargs = {}
    if _GRADIO_MAJOR >= 6:
        kwargs["css"] = CUSTOM_CSS
        kwargs["theme"] = _launch_theme
    return kwargs


def _load_metrics() -> dict:
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def get_predictor() -> DrowsinessPredictor:
    global _predictor
    if _predictor is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(f"Model not found at {MODEL_PATH}. Run: python train.py")
        _predictor = DrowsinessPredictor()
    return _predictor


def _alert_audio_output(is_alert: bool, manager: AlertSoundManager):
    path = manager.get_audio_path(is_alert)
    if path:
        return gr.update(value=path, visible=True)
    return _skip_output()


def process_image(image: np.ndarray, sound_enabled: bool):
    if image is None:
        return None, format_detection_panel("—", 0, 0, False, "Upload an image to begin", {}), gr.update()

    _image_alerts.enabled = sound_enabled
    result = get_predictor().predict_image(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    _image_alerts.reset()

    panel = format_detection_panel(
        result.label, result.confidence, result.ear_avg,
        result.alert, result.status_message, result.probabilities, result.face_detected,
    )
    return (
        cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB),
        panel,
        _alert_audio_output(result.alert, _image_alerts),
    )


def process_video(video_path: str):
    if not video_path:
        return None, format_detection_panel("—", 0, 0, False, "Upload a video file", {})

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return None, format_detection_panel("Error", 0, 0, True, "Could not open video", {})

    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    out_path = str(Path(video_path).parent / "drowsiness_output.mp4")
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    predictor = get_predictor()
    last = None
    n = 0
    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        last = predictor.predict_video_frame(frame)
        writer.write(last.annotated_frame)
        n += 1

    cap.release()
    writer.release()
    if last is None:
        return None, format_detection_panel("—", 0, 0, False, "Empty video", {})

    panel = format_detection_panel(
        last.label, last.confidence, last.ear_avg,
        last.alert, f"Processed {n} frames · {last.status_message}", last.probabilities,
    )
    return out_path, panel


def process_webcam(frame: np.ndarray, sound_enabled: bool):
    if frame is None:
        return None, format_detection_panel("—", 0, 0, False, "Enable webcam and face the camera", {}), gr.update(value="")

    _webcam_alerts.enabled = sound_enabled
    result = get_predictor().predict_video_frame(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))

    panel = format_detection_panel(
        result.label, result.confidence, result.ear_avg,
        result.alert, result.status_message, result.probabilities, result.face_detected,
    )
    return (
        cv2.cvtColor(result.annotated_frame, cv2.COLOR_BGR2RGB),
        panel,
        _webcam_alerts.get_html_update(result.alert),
    )


def build_app() -> gr.Blocks:
    with gr.Blocks(**_blocks_kwargs()) as app:
        gr.HTML(build_header_html(_load_metrics()))

        with gr.Row(elem_classes=["controls-bar"]):
            sound_enabled = gr.Checkbox(
                value=True,
                label="Accident warning audio — loops while drowsy / yawning",
                scale=3,
            )

        with gr.Tabs():
            with gr.Tab("Live Monitor"):
                gr.HTML(build_tab_intro("Live Monitor", "stream webcam · HUD overlay · looping alert"))
                with gr.Row(equal_height=True):
                    with gr.Column(scale=5, elem_classes=["feed-monitor"]):
                        cam_in = gr.Image(
                            sources=["webcam"],
                            streaming=True,
                            type="numpy",
                            label="INPUT · Camera Feed",
                            height=400,
                        )
                        cam_out = gr.Image(label="OUTPUT · Annotated Frame", height=400)
                    with gr.Column(scale=4, elem_classes=["analytics-panel"]):
                        cam_panel = gr.HTML(label="Detection Analytics")
                        cam_alert_html = gr.HTML()
                cam_in.stream(
                    fn=process_webcam,
                    inputs=[cam_in, sound_enabled],
                    outputs=[cam_out, cam_panel, cam_alert_html],
                )

            with gr.Tab("Image Analysis"):
                gr.HTML(build_tab_intro("Image Analysis", "single-frame CNN + EAR fusion"))
                with gr.Row():
                    with gr.Column(scale=1, elem_classes=["feed-monitor"]):
                        img_in = gr.Image(type="numpy", label="INPUT · Static Image", height=360)
                        img_btn = gr.Button("Run Detection", variant="primary", size="lg")
                    with gr.Column(scale=1):
                        img_out = gr.Image(label="OUTPUT · Annotated Result", height=360)
                with gr.Row():
                    img_panel = gr.HTML()
                img_audio = gr.Audio(label="Warning Audio", type="filepath", autoplay=True, interactive=False)
                img_btn.click(process_image, [img_in, sound_enabled], [img_out, img_panel, img_audio])
                img_in.change(process_image, [img_in, sound_enabled], [img_out, img_panel, img_audio])

            with gr.Tab("Video Batch"):
                gr.HTML(build_tab_intro("Video Batch", "frame-by-frame processing · export annotated MP4"))
                with gr.Row():
                    with gr.Column(elem_classes=["feed-monitor"]):
                        vid_in = gr.Video(label="INPUT · Video File")
                    with gr.Column():
                        vid_out = gr.Video(label="OUTPUT · Annotated Video")
                vid_panel = gr.HTML()
                gr.Button("Process Video", variant="primary", size="lg").click(
                    process_video, [vid_in], [vid_out, vid_panel]
                )

        gr.HTML(
            """
            <div class="footer-strip">
                CV CAPSTONE PROJECT · <span>EfficientNet-B0 Transfer Learning</span> ·
                MRL Eye Dataset · 80/20 Stratified Split · OpenCV + PyTorch
            </div>
            """
        )

    return app


demo = build_app()

if __name__ == "__main__":
    on_hf = os.getenv("SPACE_ID") is not None
    demo.launch(
        server_name="0.0.0.0" if on_hf else "127.0.0.1",
        server_port=int(os.getenv("PORT", "7860")),
        share=not on_hf and os.getenv("GRADIO_SHARE", "0") == "1",
        **_launch_kwargs(),
    )
