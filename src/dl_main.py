import os
import numpy as np
import wandb
from wandb.integration.keras import WandbMetricsLogger, WandbModelCheckpoint 
from sklearn.model_selection import GroupKFold
from sklearn.utils.class_weight import compute_class_weight
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau

from load_data import load_all_subjects_epochs
from dl_data import prepare_cnn_lstm_data
from dl_model import build_cnn_lstm

def train_model(config=None):
    # wandb init 
    run = wandb.init(project="sleep-edf-5class", config=config)
    cfg = wandb.config

    print(f"Loading epochs...")
    epochs_data, subject_ids = load_all_subjects_epochs(max_subjects=cfg.max_subjects)

    print("preparing sequences..")
    X, y = prepare_cnn_lstm_data(epochs_data, seq_len=cfg.seq_len)
    
    groups = subject_ids[cfg.seq_len:] 
    if len(groups) > len(X): groups = groups[:len(X)]
    elif len(groups) < len(X): groups = subject_ids[:len(X)]

    gkf = GroupKFold(n_splits=5) 
    train_idx, test_idx = next(gkf.split(X, y, groups))
    X_tr, X_te = X[train_idx], X[test_idx]
    y_tr, y_te = y[train_idx], y[test_idx]

    classes = np.unique(y_tr)
    cw = compute_class_weight(class_weight="balanced", classes=classes, y=y_tr)
    class_weight = dict(zip(classes, cw))

    model = build_cnn_lstm(X_tr.shape[1:], len(classes))

    callbacks = [    # Final Shape: (Samples, Seq_Len, Time, 1)

        EarlyStopping(monitor="val_loss", patience=12, restore_best_weights=True),
        ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
        WandbMetricsLogger(log_freq="epoch"),
        WandbModelCheckpoint("sleep_best_ckpt.keras", save_best_only=True, monitor="val_loss") 

    ]

    print("Training...")
    model.fit(
        X_tr, y_tr,
        validation_data=(X_te, y_te),
        epochs=cfg.epochs,
        batch_size=cfg.batch_size,
        class_weight=class_weight,
        callbacks=callbacks
    )

    loss, acc = model.evaluate(X_te, y_te)
    wandb.log({"test_accuracy": acc})
    
    run.finish()
    return acc