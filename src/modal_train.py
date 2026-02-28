"""
modal_train.py
"""
import modal

image = (
    modal.Image.from_registry("tensorflow/tensorflow:2.15.0-gpu")
    .pip_install(
        "numpy<2",
        "mne",
        "wandb",
        "scikit-learn",
        "pandas",
       
    )
    .add_local_dir(".", remote_path="/root")
)

data_volume = modal.Volume.from_name("sleep-edf-data", create_if_missing=True)

app = modal.App("sleep-staging-project")

@app.function(image=image, volumes={"/data": data_volume}, timeout=14400)
def download_data_remote():
    import os
    os.environ["IS_MODAL"] = "True"

    print("Ensuring data is downloaded to Volume...")
    from mne.datasets.sleep_physionet.age import fetch_data
    from config import SLEEP_CASSETTE_PATH

    fetch_data(subjects=range(50), recording=[1], path=SLEEP_CASSETTE_PATH, on_missing='ignore')
    print("Data check complete.")

@app.function(
    image=image,
    gpu="T4",
    volumes={"/data": data_volume},
    secrets=[modal.Secret.from_name("wandb-secret")],
    timeout=5400
)
def train_remote():
    import os
    os.environ["IS_MODAL"] = "True"
    
    from dl_main import train_model
    
    config = {
        "max_subjects": 50,
        "seq_len": 5,
        "epochs": 35,
        "batch_size": 32
    }
    
    print("Starting Training on Modal T4 GPU...")
    train_model(config)

@app.local_entrypoint()
def main():
    download_data_remote.remote()
    train_remote.remote()