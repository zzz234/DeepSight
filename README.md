# DeepSight — Screen Fatigue Risk Monitor

*An academic team project for 42028 Deep Learning and Convolutional Neural Network at the University of Technology Sydney (UTS).*

## Overview

DeepSight is a webcam-based prototype that explores viewing distance, eye-level positioning, blink status and screen time. It combines CNN classifiers with a Streamlit interface to present monitoring outputs, rule-based risk indicators and break reminders.

The team compared **ResNet18, MobileNetV2 and EfficientNet-B0** using a self-collected dataset of **80 videos from 10 participants**.

## My Contribution

- Recorded standardised video sessions for 4 of the 10 participants.
- Developed the preprocessing pipeline using **Python, OpenCV and pandas**, including video verification, metadata extraction, frame extraction and labelling.
- Implemented participant-based dataset splitting to reduce potential data leakage.
- Designed the system workflow diagram and contributed to documentation, presentation preparation and team coordination.

This repository contains the integrated team implementation.

## Project Structure

```text
DeepSight/
├── Data_preprocessing/
│   └── data_preprocess.ipynb
├── Data_training and Evaluation/
│   └── DeepSight_model_training_and_evaluation.ipynb
└── GUI/
    └── DeepSight GUI/
        ├── app.py                 # Standard monitoring
        ├── app_midas.py           # Adds approximate distance estimation
        ├── app_midas_demo.py      # Continuous presentation mode
        ├── requirement.txt
        ├── models/                # Classifier and depth-estimation modules
        ├── weights/               # GUI model checkpoints
        ├── config/                # Distance calibration parameters
        └── utils/                 # Rule-based risk scoring
```

## GUI Models

| Task | Model | Checkpoint |
|---|---|---|
| Viewing distance | ResNet18 | `best_distance_resnet18.pth` |
| Eye level | MobileNetV2 | `best_eyelevel_mobilenet_v2.pth` |
| Blink status | MobileNetV2 | `best_blink_mobilenet_v2.pth` |
| Auxiliary depth estimation | MiDaS_small | Loaded via PyTorch Hub |

MiDaS is included only in the MiDaS-enabled versions. It provides approximate calibrated distances; ResNet18 determines the distance classification. Overall risk scores are calculated using predefined rules, not a separate trained model.

**Post-report development:** The team refined the GUI after report submission. Its model configuration differs from the report's experiments, so the reported results do not represent the final GUI's performance.

## Setup

A local webcam, Python and Git are required. Run:

```bash
git clone https://github.com/zzz234/DeepSight.git
cd "DeepSight/GUI/DeepSight GUI"
python3 -m venv .venv
```

Activate the environment:

```bash
# macOS / Linux
source .venv/bin/activate
```

```powershell
# Windows PowerShell (use `py` instead of `python3` above)
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
python -m pip install -r requirement.txt
# Additional dependencies for MiDaS-enabled versions:
python -m pip install timm einops
```

Keep the supplied `weights/` and `config/` folders intact. Internet access is required for initial model downloads. Package versions are not pinned, and installation in a fresh environment has not yet been independently verified.

## Usage

From `GUI/DeepSight GUI/`, launch **one** of these entry points:

```bash
# Standard monitoring
python -m streamlit run app.py

# With MiDaS distance estimation
python -m streamlit run app_midas.py

# Continuous demo: 1-second predictions and a 1-minute break reminder
python -m streamlit run app_midas_demo.py
```

Open the URL printed in the terminal, grant camera access if prompted, and click **Start monitoring**. Press **Ctrl+C** in the terminal to shut down.

The GUI accesses the Python host's webcam through OpenCV (`camera index 0`); it is intended for local use. If the camera is unavailable, check operating-system permissions and close other applications using it.

## Results & Limitations

The original study reported the following experimental results:

| Task | Model | Test Accuracy | Test F1 |
|---|---|---|---|
| Viewing distance | EfficientNet-B0 | 70.61% | 0.7097 |
| Eye level | EfficientNet-B0 | 56.80% | 0.5608 |
| Blink behaviour | ResNet18 | 62.86% | 0.6096 |

These are exploratory results: model selection used test F1, and the later GUI configuration requires separate evaluation.

The small participant dataset limits generalisation. Single-frame blink classification does not fully capture temporal behaviour, and MiDaS distances are approximate. Future work includes more diverse data, temporal models and independent GUI evaluation.

## Data & Privacy

Original participant recordings are excluded for privacy. Reproducing training requires the original dataset and adjusted notebook paths; GUI inference uses the supplied checkpoints and a local webcam.

**DeepSight is an educational prototype, not a medical diagnostic system.**
  
