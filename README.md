# Coral Reef Health Monitoring System

Deep learning-based underwater coral reef health classification using a trained **ResNet50** classifier (`timm`), adaptive **MPRNet** blurry-image restoration, **Grad-CAM** visual explainability, and downloadable **PDF AI Analysis Reports** in **Streamlit**.

## Repository Contents

- `Coral_Reef_Health_Monitoring_ResNet50_MPRNet (1).ipynb` — Google Colab training and evaluation notebook
- `coral_resnet50_best.pth` — Trained 3-class ResNet50 model weights (stored with Git LFS)
- `coral_reef_app/` — Streamlit web application
  - `app.py` — Streamlit UI, prediction workflow, Grad-CAM display, PDF report export, prediction history
  - `model.py` — ResNet50 checkpoint loader, inference engine, Grad-CAM, and MPRNet restoration
  - `utils.py` — Notebook-matched image transforms, image quality analysis, PDF generator, history persistence
  - `requirements.txt` — Python dependencies
  - `mprnet/` — Official MPRNet denoising architecture and weights (stored with Git LFS)
  - `assets/` — Ocean theme SVG assets

## Setup & Run Locally

```bash
git lfs install
git clone https://github.com/rithi-211105/coral_reef.git
cd coral_reef
git lfs pull

python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r coral_reef_app/requirements.txt
streamlit run coral_reef_app/app.py
```

## Classes

- `0` — **Healthy Coral** (`healthy`)
- `1` — **Bleached Coral** (`bleached`)
- `2` — **Dead Coral** (`dead`)
