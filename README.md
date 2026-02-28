# DeepSleep: Sleep Stage Classification (CNN + LSTM)

![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange)
![Modal](https://img.shields.io/badge/Cloud-Modal-green)
![WandB](https://img.shields.io/badge/Tracking-WandB-yellow)

A robust Deep Learning pipeline for automatic sleep staging using the **Sleep-EDFx** dataset. This project implements a **Hybrid CNN-LSTM** architecture to classify single-channel EEG signals into 5 sleep stages (W, N1, N2, N3, REM) according to AASM standards.

The project uses a **Serverless GPU training pipeline** using [Modal](https://modal.com) and real-time experiment tracking with [Weights & Biases](https://wandb.ai).

## Project Overview

Sleep staging is traditionally done manually by clinicians looking at 30-second epochs of EEG data. This project automates that process using Deep Learning.

*   **Dataset:** Sleep-EDF Expanded (PhysioNet).
*   **Input:** Single-channel EEG (Fpz-Cz), sampled at 100Hz.
*   **Context:** Sequence learning (analyzing multiple epochs at once to capture sleep cycles).
*   **Classes:** 5 (Wake, N1, N2, N3, REM). *Note: Stage 3 and 4 are merged into N3.*
*   **Performance:** Achieved ~85.2% accuracy on 50 subjects.

## Model Architecture

The model treats sleep staging as a sequence-to-sequence classification problem.

1.  **Input:** A sequence of raw EEG epochs. Shape: `(Batch, Sequence_Length, 3000, 1)`.
2.  **Feature Extractor (TimeDistributed CNN):**
    *   Each 30-second epoch (3000 samples) is processed independently by a 1D Convolutional Neural Network.
    *   **Small Kernels:** Capture high-frequency features.
    *   **Large Kernels:** Capture low-frequency features (Delta/Theta waves).
    *   **Pooling:** Reduces dimensionality while preserving features.
3.  **Sequence Learning (LSTM):**
    *   The extracted features from the sequence are fed into an LSTM (Long Short-Term Memory) layer.
    *   This learns the temporal rules of sleep (e.g., N2 usually follows N1, REM usually follows N2).
4.  **Classification:**
    *   A Dense layer with Softmax activation outputs probabilities for the 5 classes.

## Project Structure

*   `config.py`: Central configuration (paths, sampling rates, environment flags).
*   `load_data.py`: Robust data loader using MNE (Handles downloading, parsing EDF files, and annotation mapping).
*   `dl_data.py`: Preprocessing logic, including Z-score scaling and sequence generation.
*   `dl_model.py`: Keras definition of the CNN-LSTM architecture.
*   `dl_main.py`: Main training loop, callbacks, and WandB logging.
*   `modal_train.py`: Cloud orchestrator for running on Modal GPUs (T4/A10G).

## Setup & Installation

### 1. Local Requirements
Ensure you have Python 3.10+ installed.

```bash
pip install tensorflow numpy<2 pandas scikit-learn mne wandb modal
```
*Note: `numpy<2` is required to prevent conflicts with TensorFlow 2.15.*

### 2. Cloud Setup (Modal)
This project uses Modal to run training on cloud GPUs without local hardware.
```bash
pip install modal
modal setup
```

### 3. Experiment Tracking (WandB)
Log in to Weights & Biases to track accuracy and loss curves.
```bash
wandb login
```
You will also need to add your API key to Modal:
```bash
modal secret create wandb-secret WANDB_API_KEY=your_api_key_here
```

## How to Run

### Option A: Run on Cloud 

**Step 1: Download Data**
This creates the volume and downloads the Sleep-EDF dataset to the cloud.
```bash
modal run modal_train.py
```

**Step 2: Start Training**
This spins up a T4 GPU, loads the cached data from the volume, and trains the model.
```bash
modal run modal_train.py
```

### Option B: Run Locally
If you have a powerful GPU locally:
1.  Open `config.py` and set `IS_MODAL = False`.
2.  Run:
    ```bash
    python dl_main.py
    ```

## Hyperparameters

| Parameter | Value | Description |
| :--- | :--- | :--- |
| **Sequence Length** | 5 | Number of epochs fed to LSTM context |
| **Batch Size** | 32 | Standard batch size for generalization |
| **Epochs** | 35 | With Early Stopping (Patience=12)|
| **Optimizer** | Adam | Learning Rate handled by Scheduler |
| **Loss Function** | Sparse Categorical Crossentropy | Multi-class classification |

## Tech Stack Details
*   **MNE-Python:** Used for parsing .edf files, extracting annotations, and handling signal frequency.
*   **TensorFlow/Keras:** The deep learning framework.
*   **Modal:** Python-based serverless platform. Allows running this code on cloud GPUs with zero infrastructure setup.
*   **WandB:** Logs training metrics, system usage (GPU/RAM), and saves the best model artifacts.

## License
The Sleep-EDF dataset is provided by PhysioNet.