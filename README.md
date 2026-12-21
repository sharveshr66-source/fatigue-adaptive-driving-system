# Fatigue-Adaptive Driving System Using Machine Learning

## 1. Project Overview

This project presents a fatigue-adaptive driving framework that analyzes hand movement patterns and participant feedback to identify fatigue levels during simulated driving activities.

The framework uses movement-based measurements, statistical feature extraction, fatigue-related energy values, and ground-truth classification to distinguish between three fatigue categories: Safe, Moderate, and Critical.

The primary objective is to investigate the relationship between hand movement characteristics, fatigue indicators, and simulated driving behaviour.

## 2. Dataset Description

The dataset contains 42,000 movement observations collected across 35 participants and 35 sessions, along with 2,800 feedback events.

### Dataset Statistics

| Parameter | Value |
|---|---:|
| Total movement observations | 42,000 |
| Total participants | 35 |
| Total sessions | 35 |
| Feedback events | 2,800 |
| Total columns | 30 |
| Classification categories | 3 |

### 2.1 Fatigue Classification

The dataset contains three ground-truth fatigue categories.

| Label | Fatigue Category | Records |
|---|---|---:|
| 0 | Safe | 10,379 |
| 1 | Moderate | 21,182 |
| 2 | Critical | 10,439 |

### 2.2 Dataset Features

The 30 columns include the following feature groups:

**Participant and Session Information**
- Participant_ID
- Session_ID
- Timestamp

**Movement Measurements**
- Velocity
- Acceleration
- Movement_Intensity
- Movement_Duration
- Micro_Rest_Time
- Gesture_Frequency

**Driving Measurements**
- Car_Speed
- Steering_Intensity
- Movement_Smoothness

**Fatigue Information**
- Fatigue_Energy
- Ground_Truth_Label
- Ground_Truth_Reason

**Feedback Information**
- Feedback_Event
- Feedback_ID
- Participant_Response

**Statistical Features**
- Velocity_Mean
- Velocity_SD
- Acceleration_Mean
- Acceleration_SD
- Movement_Intensity_Mean
- Movement_Intensity_SD
- Movement_Duration_Mean
- Movement_Duration_SD
- Micro_Rest_Time_Mean
- Micro_Rest_Time_SD
- Gesture_Frequency_Mean
- Gesture_Frequency_SD

## 3. Methodology

The proposed framework follows these main stages:

1. Movement data acquisition.
2. Data preprocessing and feature extraction.
3. Fatigue-related feature analysis.
4. Ground-truth fatigue classification.
5. Machine learning model development and evaluation.
6. Fatigue-adaptive driving analysis.

## 4. Dataset Structure

The original dataset is maintained as an Excel workbook containing movement measurements, feedback records, fatigue labels, and statistical features.

The participant-level dataset is not included in this public repository.

## 5. Repository Structure

```text
fatigue-adaptive-driving-system/
│
├── README.md
├── data/
│   └── README.md
│
├── preprocessing/
│   └── preprocessing.py
│
├── models/
│   ├── train_model.py
│   └── evaluate_model.py
│
├── scripts/
│   └── generate_figures.py
│
└── results/
    └── README.md
```

The structure describes the intended organization of the project. Files will be added as they are prepared for release.

## 6. Technologies

- Python
- Pandas
- NumPy
- Scikit-learn
- Machine Learning
- Data Visualization
- Unreal Engine
- Leap Motion Hand Tracking

## 7. Data Availability

The study dataset contains 42,000 movement observations and 2,800 feedback events from 35 participants. Participant-level records are not distributed through this public repository. Access may be considered upon reasonable request, subject to participant consent and applicable institutional data-sharing requirements.

## 8. Code Availability

The source code, preprocessing scripts, model configurations, evaluation scripts, and figure-generation scripts will be maintained in this GitHub repository as they are prepared and approved for release.

Repository: https://github.com/sharveshr66-source/fatigue-adaptive-driving-system

## 9. Privacy and Ethics

Participant-related information must be handled according to applicable institutional requirements and participant consent. Identifiable or sensitive participant-level records should not be publicly distributed without appropriate authorization.

## 10. License

A suitable open-source license will be added after ownership and distribution permissions are confirmed.
