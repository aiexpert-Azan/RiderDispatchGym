# Kaggle PPO workflow

Use synthetic scenarios only. The hackathon MVP does not integrate Meituan or any other
real-world dataset. In Kaggle, select a GPU accelerator, then run these notebook cells.

## 1. Clone the repository

Replace `YOUR_GITHUB_USERNAME` with the account/repository location where this project
is hosted:

```python
!git clone https://github.com/YOUR_GITHUB_USERNAME/RiderDispatch-Gym.git
%cd RiderDispatch-Gym
```

## 2. Install dependencies and the package

```python
!pip install -r requirements.txt
!pip install -e .
```

## 3. Check CUDA availability

```python
import torch
print("CUDA available:", torch.cuda.is_available())
print("GPU:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
```

## 4. Train PPO for the initial 20,000 timesteps

Training files are written under `/kaggle/working/`:

```python
!python scripts/train_ppo.py --timesteps 20000 --seed 42 --device auto --output-dir /kaggle/working/rider-dispatch-model
```

The script prints the actual device selected and saves `ppo_rider_dispatch.zip`,
`training_config.json`, `training_metrics.csv`, and `model_metadata.json`.

## 5. Evaluate held-out seeds

```python
!python scripts/evaluate.py --model /kaggle/working/rider-dispatch-model/ppo_rider_dispatch.zip --seeds 100 101 102 103 104 105 106 107 108 109 --output /kaggle/working/rider-dispatch-model/heldout_metrics.json
```

## 6. Bundle model and metadata

```python
!cd /kaggle/working && zip -r rider-dispatch-model.zip rider-dispatch-model
```

Use Kaggle's right-hand **Output** panel to download `rider-dispatch-model.zip`.
Alternatively, make the files available in a Kaggle notebook output and download
the ZIP from the notebook's output files.

## 7. Install locally and run CPU inference

Extract the ZIP on your development machine, then copy
`ppo_rider_dispatch.zip` into the repository's `models/` folder. Keep
`model_metadata.json` beside it (or copy the entire output folder). In the project
PowerShell terminal:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e .
python scripts\run_trained_agent.py --model models\ppo_rider_dispatch.zip --seed 2025 --trace artifacts\local_episode.json
```

The local script explicitly loads PPO on CPU, runs deterministic predictions,
writes a JSON episode trace and independently verifies its reward/events.
