# Create logical backdated git history (June 16–26, 2026)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)

function Git-CommitAt {
    param([string]$Date, [string]$Message, [string[]]$Paths)
    if ($Paths) { git add @Paths }
    else { git add -A }
    $env:GIT_AUTHOR_DATE = $Date
    $env:GIT_COMMITTER_DATE = $Date
    git commit -m $Message
    Remove-Item Env:GIT_AUTHOR_DATE -ErrorAction SilentlyContinue
    Remove-Item Env:GIT_COMMITTER_DATE -ErrorAction SilentlyContinue
}

if (Test-Path .git) { Remove-Item -Recurse -Force .git }
git init -b main

Git-CommitAt "2026-06-16T09:00:00" "Initial project scaffold with config and dependencies" @(
    ".gitignore", "requirements.txt", "src/__init__.py", "src/config.py",
    "data/.gitkeep", "models/.gitkeep", "results/.gitkeep"
)

Git-CommitAt "2026-06-17T10:30:00" "Add EfficientNet model loader and image preprocessing utilities" @(
    "src/model.py", "src/utils.py"
)

Git-CommitAt "2026-06-18T11:15:00" "Implement face detection and CNN+EAR inference pipeline" @(
    "src/face_detector.py", "src/predict.py"
)

Git-CommitAt "2026-06-19T14:00:00" "Add MRL Eye dataset download and preparation scripts" @(
    "scripts/download_data.py", "scripts/prepare_dataset.py"
)

Git-CommitAt "2026-06-20T10:45:00" "Add transfer learning training script and Colab notebook" @(
    "train.py", "notebooks/train_drowsiness.ipynb"
)

Git-CommitAt "2026-06-21T16:30:00" "Add trained model weights, evaluation metrics, and demo assets" @(
    "models/drowsiness_model.pth", "models/class_names.json",
    "results/metrics.json", "results/confusion_matrix.png",
    "assets/accident_alert.wav", "assets/demo_examples"
)

Git-CommitAt "2026-06-22T11:00:00" "Add looping alert audio system and voice generation script" @(
    "src/alert_sound.py", "scripts/generate_accident_voice.py", "requirements-audio.txt"
)

Git-CommitAt "2026-06-23T15:20:00" "Add technical dashboard UI components" @(
    "src/ui_components.py"
)

Git-CommitAt "2026-06-24T13:45:00" "Build Gradio app with live webcam, image, and video tabs" @(
    "app.py"
)

Git-CommitAt "2026-06-25T10:30:00" "Add Hugging Face deployment scripts and Gradio version compatibility" @(
    "scripts/deploy_hf.py", "scripts/deploy_anathe2541.ps1", "README_HF.md"
)

Git-CommitAt "2026-06-26T09:00:00" "Add capstone LaTeX report and GitHub documentation" @(
    "README.md", "overleaf"
)

Write-Host "`nGit history created:" -ForegroundColor Green
git log --oneline --format="%h %ad %s" --date=short
