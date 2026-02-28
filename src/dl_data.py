"""
dl_data.py
"""
import numpy as np
import mne 
from mne.epochs import Epochs

def prepare_cnn_lstm_data(epochs, seq_len=5):
    """
    Args:
        epochs: MNE Epochs object
        seq_len: int
    """
    data = epochs.get_data()          # Shape: (N, Ch, Time)
    labels = epochs.events[:, -1]     # Shape: (N,)

    # Extract single channel (EEG) -> Shape: (N, Time)
    x = data[:, 0, :]                 

    mean = x.mean(axis=1, keepdims=True)
    std = x.std(axis=1, keepdims=True)
    x = (x - mean) / (std + 1e-8)

    X_seq, y_seq = [], []
    
    for i in range(len(x) - seq_len):
        X_seq.append(x[i : i + seq_len])
        y_seq.append(labels[i + seq_len - 1]) 

    X = np.array(X_seq)[..., np.newaxis] 
    y = np.array(y_seq)
    
    return X, y