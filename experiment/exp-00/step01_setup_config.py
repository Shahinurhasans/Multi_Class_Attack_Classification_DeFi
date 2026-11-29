# ============================================================
# EXP-00 | STEP 1: Install Packages, Check T4x2 GPUs & Set Paths
# ============================================================

import os
import sys
import json
import subprocess

# 1. Install only missing packages (keep Kaggle's prebuilt CUDA torch/xgboost/lightgbm)
packages = ["iterative-stratification", "ijson"]
subprocess.check_call([sys.executable, "-m", "pip", "install", "-q"] + packages)

import numpy as np
import pandas as pd
import torch

# 2. Check Kaggle GPUs (T4 x 2) and CPU cores
SEED = 42
N_FOLDS = 5
np.random.seed(SEED)
torch.manual_seed(SEED)

num_gpus = torch.cuda.device_count()
print("CPU cores :", os.cpu_count())
print("GPUs found:", num_gpus)
for i in range(num_gpus):
    name = torch.cuda.get_device_name(i)
    mem_gb = torch.cuda.get_device_properties(i).total_memory / (1024 ** 3)
    print(f"  GPU {i}: {name} ({mem_gb:.1f} GB)")

# 3. Fixed 8 classes (exploit_contract is dropped)
LABELS8 = [
    "benign",
    "phishing",
    "honeypot",
    "rug_pull",
    "address_poisoning",
    "malicious_mev",
    "flash_loan_attack",
    "spam_impersonation_token",
]
ATTACK_LABELS = LABELS8[1:]  # 7 attack labels; benign = all 7 are 0

# Full target counts (41,837 contracts) used to match class imbalance in demo
FULL_COUNTS = {
    "benign": 7000,
    "phishing": 3710,
    "honeypot": 6780,
    "rug_pull": 6940,
    "address_poisoning": 6240,
    "malicious_mev": 3013,
    "flash_loan_attack": 1454,
    "spam_impersonation_token": 6700,
}

# 4. Set Kaggle demo dataset & candidates paths
DEMO_INPUT_ROOT = "/kaggle/input/datasets/zerotoinfinitya/demooo-dataset"
CANDIDATES_CSV = "/kaggle/input/datasets/zerotoinfinitya/addressess/etherscan_candidates.csv"

def find_file(filename, roots):
    for root_dir in roots:
        if not os.path.exists(root_dir):
            continue
        direct = os.path.join(root_dir, filename)
        if os.path.exists(direct):
            return direct
        for root, _, files in os.walk(root_dir):
            if filename in files:
                return os.path.join(root, filename)
    return None

MASTER_CSV = find_file("master_demo_dataset.csv", [DEMO_INPUT_ROOT, "/kaggle/input", "/kaggle/working"])
if not os.path.exists(CANDIDATES_CSV):
    CANDIDATES_CSV = find_file("etherscan_candidates.csv", ["/kaggle/input", "/kaggle/working"])

if MASTER_CSV is None:
    raise FileNotFoundError(f"Could not find master_demo_dataset.csv inside {DEMO_INPUT_ROOT}!")
if CANDIDATES_CSV is None:
    raise FileNotFoundError("Could not find etherscan_candidates.csv!")

DEMO_DIR = os.path.dirname(MASTER_CSV)

# 5. Output directories on Kaggle
WORK_DIR = "/kaggle/working/exp00"
CACHE_DIR = os.path.join(WORK_DIR, "cache")
SPLIT_DIR = os.path.join(CACHE_DIR, "splits")
RESULT_DIR = os.path.join(WORK_DIR, "results")

for folder in [WORK_DIR, CACHE_DIR, SPLIT_DIR, RESULT_DIR]:
    os.makedirs(folder, exist_ok=True)

print("\nPaths ready:")
print("  DEMO_DIR      :", DEMO_DIR)
print("  MASTER_CSV    :", MASTER_CSV)
print("  CANDIDATES_CSV:", CANDIDATES_CSV)
print("  WORK_DIR      :", WORK_DIR)
print("\nStep 1 OK!")
