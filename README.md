<p align="center">
  <img src=".github/assets/banner.png" alt="Driver Drowsiness Detection" width="100%"/>
</p>

<h1 align="center">Driver Drowsiness Detection</h1>

<p align="center"><i>Real-time driver fatigue monitoring with EfficientNet-B0 and eye-aspect-ratio fusion</i></p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white" alt="PyTorch"/>
  <img src="https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/MediaPipe-0097A7?style=for-the-badge&logo=google&logoColor=white" alt="MediaPipe"/>
  <img src="https://img.shields.io/badge/Accuracy-98.75%25-0f766e?style=for-the-badge" alt="Accuracy"/>
  <img src="https://img.shields.io/badge/License-MIT-16a34a?style=for-the-badge" alt="License"/>
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/anathe2541/driver-drowsiness-detection"><b>🚀 Live demo</b></a> · <a href="#results"><b>Results</b></a> · <a href="#quick-start"><b>Quick start</b></a> · <a href="https://my-portfolio-main-anwar.vercel.app"><b>Author</b></a>
</p>

---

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

---

## 👤 Author

**Anwar Gashaw Yimam**: AI Engineer & Full-Stack Developer · MSc in Artificial Intelligence, Addis Ababa University

<p>
  <a href="https://my-portfolio-main-anwar.vercel.app"><img src="https://img.shields.io/badge/Portfolio-0f766e?style=for-the-badge&logo=vercel&logoColor=white" alt="Portfolio"/></a>
  <a href="https://www.linkedin.com/in/anwar-gashaw-yimam-518335260/"><img src="https://img.shields.io/badge/LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white" alt="LinkedIn"/></a>
  <a href="https://github.com/reyan2541"><img src="https://img.shields.io/badge/GitHub-181717?style=for-the-badge&logo=github&logoColor=white" alt="GitHub"/></a>
</p>

## 📄 License

Released under the [MIT License](LICENSE). If this project helped you, consider giving it a ⭐.
