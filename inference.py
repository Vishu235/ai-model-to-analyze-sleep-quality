import numpy as np
import tensorflow as tf
import mne
from scipy.signal import butter, filtfilt

# ==============================
# CONFIGURATION
# ==============================

MODEL_PATH = "sleep_best_ckpt.keras"
EDF_PATH = "your_file.edf"  # Replace with actual EDF path
SEQ_LEN = 5
SAMPLING_RATE = 100
EPOCH_SECONDS = 30
LOWCUT = 0.5
HIGHCUT = 30.0

# ==============================
# LOAD MODEL
# ==============================

print("Loading trained model...")
model = tf.keras.models.load_model(MODEL_PATH)
print("Model loaded successfully.\n")

# ==============================
# SIGNAL PREPROCESSING
# ==============================

def bandpass_filter(signal, lowcut, highcut, fs, order=4):
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    return filtfilt(b, a, signal)

def load_and_preprocess_edf(path):
    print("Loading EDF file...")
    raw = mne.io.read_raw_edf(path, preload=True, verbose=False)

    # Try to pick EEG Fpz-Cz
    if 'EEG Fpz-Cz' in raw.ch_names:
        raw.pick_channels(['EEG Fpz-Cz'])
    else:
        raw.pick_types(eeg=True)
        raw.pick_channels([raw.ch_names[0]])

    signal = raw.get_data()[0]

    print("Applying bandpass filter...")
    signal = bandpass_filter(signal, LOWCUT, HIGHCUT, SAMPLING_RATE)

    print("Segmenting into 30s epochs...")
    samples_per_epoch = EPOCH_SECONDS * SAMPLING_RATE
    n_epochs = len(signal) // samples_per_epoch
    signal = signal[:n_epochs * samples_per_epoch]

    epochs = signal.reshape(n_epochs, samples_per_epoch)

    print("Applying subject-wise Z-score normalization...")
    mean = np.mean(epochs, axis=1, keepdims=True)
    std = np.std(epochs, axis=1, keepdims=True) + 1e-8
    epochs = (epochs - mean) / std

    return epochs

# ==============================
# SEQUENCE GENERATION
# ==============================

def create_sequences(epochs, seq_len=5):
    X_seq = []
    for i in range(len(epochs) - seq_len + 1):
        X_seq.append(epochs[i:i+seq_len])
    X = np.array(X_seq)[..., np.newaxis]
    return X

# ==============================
# SLEEP METRICS
# ==============================

def compute_total_sleep_time(stages):
    sleep_epochs = [s for s in stages if s != 0]
    return len(sleep_epochs) * EPOCH_SECONDS / 60

def compute_sleep_efficiency(stages):
    total_time = len(stages) * EPOCH_SECONDS / 60
    tst = compute_total_sleep_time(stages)
    return tst / total_time if total_time > 0 else 0

def compute_waso(stages):
    sleep_started = False
    waso_epochs = 0
    for s in stages:
        if s != 0:
            sleep_started = True
        if sleep_started and s == 0:
            waso_epochs += 1
    return waso_epochs * EPOCH_SECONDS / 60

def compute_stage_percentage(stages, stage_label):
    total_sleep_epochs = len([s for s in stages if s != 0])
    if total_sleep_epochs == 0:
        return 0
    return stages.count(stage_label) / total_sleep_epochs

def compute_fragmentation_index(stages):
    transitions = sum(1 for i in range(1, len(stages)) if stages[i] != stages[i-1])
    return transitions / len(stages)

def compute_sqi(stages):
    SE = compute_sleep_efficiency(stages)
    WASO = compute_waso(stages)
    pct_N3 = compute_stage_percentage(stages, 3)
    pct_REM = compute_stage_percentage(stages, 4)

    SE_norm = SE * 100
    restorative = (pct_N3 + pct_REM) * 100
    total_minutes = len(stages) * EPOCH_SECONDS / 60
    WASO_norm = (WASO / total_minutes) * 100 if total_minutes > 0 else 0

    alpha = 0.4
    beta = 0.4
    gamma = 0.2

    sqi = alpha * SE_norm + beta * restorative - gamma * WASO_norm
    sqi = max(0, min(100, sqi))
    return sqi

# ==============================
# MAIN PIPELINE
# ==============================

def main():
    epochs = load_and_preprocess_edf(EDF_PATH)
    X = create_sequences(epochs, SEQ_LEN)

    print("Running inference...")
    predictions = model.predict(X, verbose=0)
    pred_labels = predictions.argmax(axis=1)

    # Align predictions (last epoch in each sequence)
    stages = pred_labels.tolist()

    stage_map = {
        0: "Wake",
        1: "N1",
        2: "N2",
        3: "N3",
        4: "REM"
    }

    print("\n===== Sleep Architecture =====")
    print(f"Total Sleep Time (min): {compute_total_sleep_time(stages):.2f}")
    print(f"Sleep Efficiency: {compute_sleep_efficiency(stages)*100:.2f}%")
    print(f"WASO (min): {compute_waso(stages):.2f}")
    print(f"%N3: {compute_stage_percentage(stages, 3)*100:.2f}%")
    print(f"%REM: {compute_stage_percentage(stages, 4)*100:.2f}%")
    print(f"Fragmentation Index: {compute_fragmentation_index(stages):.3f}")

    sqi = compute_sqi(stages)
    print("\n===== Sleep Quality Score =====")
    print(f"Sleep Quality Score (0-100): {sqi:.2f}")

if __name__ == "__main__":
    main()