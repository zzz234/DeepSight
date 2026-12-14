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
