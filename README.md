# DeepSight — Screen Fatigue Risk Monitor

*An academic team project developed for 42028 Deep Learning and Convolutional Neural Network at the University of Technology Sydney (UTS).*

## Project Overview

DeepSight is a webcam-based screen fatigue risk monitoring system designed to help users become more aware of potentially unhealthy screen habits.

The system combines **computer vision, CNN-based deep learning, and real-time monitoring** to analyse four factors: viewing distance, eye-level positioning, blink behaviour, and screen time.

The project evaluated three transfer learning architectures — **ResNet18, MobileNetV2, and EfficientNet-B0** — using a self-collected dataset of 80 videos from 10 participants. The selected models were integrated into a **Streamlit interface** that provides real-time monitoring, risk indicators, and behavioural reminders.

## My Contribution

I contributed to dataset collection, data preprocessing, system workflow design, documentation, and team coordination.

My responsibilities included:

- Recording video sessions for 4 of the 10 participants using a standardised protocol.
- Developing the data preprocessing pipeline using **Python, OpenCV, and pandas**, including video verification, metadata extraction, frame extraction, and label assignment.
- Implementing participant-based dataset splitting to reduce potential data leakage.
- Designing the overall system workflow diagram.
- Contributing to the project report, presentation preparation, and group discussions.

## Repository Overview

This repository presents the DeepSight team project, including its implementation, model evaluation, and supporting documentation.

## Data Availability & Privacy

Due to privacy and confidentiality considerations, the original webcam recordings collected from participants have not been uploaded to this repository.

As a result, some parts of the data preprocessing and model training pipeline may not be fully reproducible without the original dataset.

The repository is intended to demonstrate the project's methodology, implementation, and technical workflow while protecting participants' personal data.


## Project Structure

The repository contains data preprocessing and model experimentation notebooks, alongside a Streamlit-based real-time monitoring prototype.

```text
DeepSight/
├── README.md
│
├── Data_preprocessing/
│   └── data_preprocess.ipynb                    # Video preprocessing, frame extraction and dataset splitting
│
├── Data_training and Evaluation/
│   └── DeepSight_model_training_and_evaluation.ipynb
│       # CNN training, model comparison, evaluation and MiDaS calibration
│
└── GUI/
    └── DeepSight GUI/
        ├── app.py                              # CNN-based monitoring interface
        ├── app_midas.py                        # Monitoring with MiDaS distance estimation
        ├── app_midas_demo.py                   # Demo mode with accelerated break reminders
        ├── requirement.txt                     # Python dependencies
        │
        ├── config/
        │   └── distance_config.json           # Distance calibration parameters and thresholds
        │
        ├── models/
        │   ├── blink_model.py                  # Blink-status classification
        │   ├── distance_model.py               # CNN-based viewing-distance classification
        │   ├── distance_model_midas.py         # Distance classification with MiDaS estimation
        │   └── eyelevel_model.py               # Eye-level classification
        │
        ├── utils/
        │   └── risk_calculator.py              # Rule-based risk scoring
        │
        └── weights/
            ├── best_blink_mobilenet_v2.pth     # Blink model checkpoint
            ├── best_distance_resnet18.pth      # Distance model checkpoint
            └── best_eyelevel_mobilenet_v2.pth  # Eye-level model checkpoint
```

## Results & Limitations

### Model Performance

Three transfer learning architectures (ResNet18, MobileNetV2, and EfficientNet-B0) were evaluated across three classification tasks. The best-performing model was selected for each task based on F1-score.

| Classification Task | Selected Model | Test Accuracy | Test F1-Score |
|---|---|---|---|
| Viewing Distance | EfficientNet-B0 | 70.61% | 0.7097 |
| Eye Level | EfficientNet-B0 | 56.80% | 0.5608 |
| Blink Behaviour | ResNet18 | 62.86% | 0.6096 |

The viewing distance classifier achieved the strongest performance, while blink classification remained challenging due to the temporal nature of blinking and the use of single image frames.

### Limitations

- **Limited dataset:** The dataset contained 80 videos from 10 participants, which may limit generalisation to different users and environments.
- **Blink classification:** Single-frame CNN models cannot fully capture temporal blinking patterns.
- **Eye-level classification:** Subtle differences in head positioning make classification challenging.
- **Distance estimation:** MiDaS provides approximate distance estimates rather than precise physical measurements.
- **Real-world evaluation:** Further testing is needed across different cameras, lighting conditions and user environments.

Future improvements could include collecting a larger and more diverse dataset, exploring temporal models such as CNN-LSTM or 3D CNN, and improving depth estimation calibration.
  
