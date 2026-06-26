# Driver Drowsiness Detection

**Author:** Anwar Gashaw · **ID:** GSR/8817/18  
**Live demo:** [Hugging Face Spaces](https://huggingface.co/spaces/anathe2541/driver-drowsiness-detection)

Real-time driver fatigue monitoring using **EfficientNet-B0** transfer learning + **MediaPipe/OpenCV EAR** fusion.

## Problem Statement

> Given a live video of a driver's face, the system will detect signs of drowsiness such as prolonged eye closure and yawning so that timely warnings can reduce fatigue-related road accidents.

## Results

| Metric | Value |
|--------|-------|
| **Accuracy** | 98.75% |
| **F1 Macro** | 98.75% |
| **Classes** | Awake, Drowsy, Yawning |
| **Dataset** | MRL Eye Dataset |

## Features

- Live webcam monitoring with HUD overlay
- Image and video batch analysis
- Looping accident-warning audio when drowsy
- Dark technical dashboard UI

## Quick Start

```bash
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:7860

## Training

```bash
python scripts/download_data.py
python scripts/prepare_dataset.py
python train.py --epochs 8 --batch-size 64 --max-per-class 1200
```

## Deploy to Hugging Face

```bash
pip install huggingface_hub
$env:HF_TOKEN = "hf_your_token"
python scripts/deploy_hf.py --username YOUR_USERNAME
```

## Project Structure

```
├── app.py              # Gradio web application
├── train.py            # Training script
├── src/                # Core modules (model, predict, face detector, UI)
├── scripts/            # Data prep, deploy, audio generation
├── models/             # Trained weights
├── results/            # Metrics and confusion matrix
├── assets/             # Alert audio and demo images
├── notebooks/          # Colab training notebook
└── overleaf/           # LaTeX capstone report
```

## License

MIT
