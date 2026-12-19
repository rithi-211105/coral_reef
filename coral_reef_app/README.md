# Coral Reef Health Monitoring System

An interactive Streamlit web application powered by a trained **ResNet50 Deep Learning** model (`timm` ResNet-50) to classify underwater coral reef images into three health categories:

1. **Healthy Coral** (Class index `0`, label `healthy`)
2. **Bleached Coral** (Class index `1`, label `bleached`)
3. **Dead Coral** (Class index `2`, label `dead`)

---

## Project Structure

```text
coral_reef_app/
├── app.py                     # Streamlit UI, ocean theme, upload & prediction workflow
├── model.py                   # ResNet50 architecture, checkpoint loading, and inference
├── utils.py                   # Preprocessing, image validation, and image quality analysis
├── requirements.txt           # Python dependencies
├── README.md                  # Setup and execution guide
├── coral_resnet50_best.pth    # Place your trained ResNet50 checkpoint here
└── assets/
    ├── reef_banner.svg        # Underwater ocean hero theme graphic
    └── coral_logo.svg         # Application emblem
```

---

## Model & Preprocessing Alignment

All inference settings in `model.py` and `utils.py` match the training notebook (`Coral_Reef_Health_Monitoring_ResNet50_MPRNet (1).ipynb`):

- **Architecture:** `timm.create_model("resnet50", pretrained=False, num_classes=3)` (`Linear(in_features=2048, out_features=3, bias=True)` head)
- **Checkpoint Format:** PyTorch `state_dict` saved in `coral_resnet50_best.pth`
- **Image Size:** `224 × 224` RGB (`transforms.Resize((224, 224))`)
- **Normalization:** ImageNet mean `[0.485, 0.456, 0.406]` and std `[0.229, 0.224, 0.225]`
- **Class Mapping:** `0: healthy`, `1: bleached`, `2: dead`
- **Inference Mode:** `model.eval()` with `torch.no_grad()`, cached once via `@st.cache_resource`, compatible with both CPU and CUDA GPU

---

## Setup & Installation

1. **Provide your trained model weights (`coral_resnet50_best.pth`)**
   Either copy your trained `coral_resnet50_best.pth` file into `coral_reef_app/` (or the parent `DL_Capstone/` folder):
   ```text
   coral_reef_app/coral_resnet50_best.pth
   ```
   Or upload `coral_resnet50_best.pth` directly from your computer in the app's setup panel when you open it in the browser (it validates the ResNet50 `state_dict` and saves it to `coral_reef_app/coral_resnet50_best.pth`).

2. **Create and activate a virtual environment (recommended)**
   ```bash
   cd coral_reef_app
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

---

## Running the Application

Start the Streamlit server from inside `coral_reef_app/`:

```bash
streamlit run app.py
```

Then open the local URL printed in your terminal (typically `http://localhost:8501`).

---

## Disclaimer

This application uses a prototype deep learning classifier trained on a balanced 1,200-image subset (400 images per class). Predicted categories and softmax percentages represent **model confidence estimates**, not guaranteed biological certainty, and the image quality indicator measures photographic clarity rather than biological coral health.
