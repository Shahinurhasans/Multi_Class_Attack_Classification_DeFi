# ============================================================================
# CELL 1 — SETUP + LOAD PREVIOUS-RUN CACHE + BUILD SPLITS (seed=42)
# Colab Pro L4 (22 GB VRAM, 53 GB RAM, 12 vCPUs). Single seed. The later
# single-model cells reuse the variables this cell leaves in the global
# namespace (df, Y8, Y7, feat_df, meta_df, EVENT_*, OPCODE_SEQS, GROUPS, FOLDS,
# SEED, N_FOLDS, PRED_CLS_DIR, PRED_DEEP_DIR, RESULT_DIR, LABELS8, N, ...).
#
# This cell pulls the previous-run Stage 2 cache directly from Google Drive via
# gdown (public-share folder), auto-flattens whatever directory structure Drive
# produces, loads the features and event/opcode tensors, builds the clone-group
# Union-Find and the clone-grouped 5-fold CV split, and reports resumable state.
# ============================================================================

import os, sys, time, json, subprocess, shutil, warnings
warnings.filterwarnings("ignore")

# ---- L4 perf env (must be set before torch is imported in later cells) -----
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,max_split_size_mb:512")
os.environ.setdefault("TORCH_CUDNN_V8_API_ENABLED", "1")
_cpu = os.cpu_count() or 2
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_k, str(_cpu))

# ---- Workspace layout on Colab local SSD -----------------------------------
WORK          = "/content/defi_run"
CACHE_DIR     = f"{WORK}/cache"
RESULT_DIR    = f"{WORK}/results"
SPLIT_DIR     = f"{CACHE_DIR}/splits"
PRED_CLS_DIR  = f"{CACHE_DIR}/preds_classical"
PRED_DEEP_DIR = f"{CACHE_DIR}/preds_deep"
STAGING       = f"{WORK}/_staging"
for _d in (WORK, CACHE_DIR, RESULT_DIR, SPLIT_DIR, PRED_CLS_DIR, PRED_DEEP_DIR, STAGING):
    os.makedirs(_d, exist_ok=True)

# ---- Install only what's missing -------------------------------------------
for _pkg, _mod in [
    ("gdown", "gdown"),
    ("iterative-stratification", "iterstrat"),
    ("catboost", "catboost"),
    ("lightgbm", "lightgbm"),
    ("xgboost", "xgboost"),
]:
    try:
        __import__(_mod)
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", _pkg])

# ---- Pull previous-run Stage 2 cache from the shared Drive folder ----------
# Replace FOLDER_URL with your own share link if you rerun this on a different
# Drive account. The folder must be set to "Anyone with the link can view".
FOLDER_URL = "https://drive.google.com/drive/folders/1n7mb9-Q83nV8RjXXtK_pfevrRwS3YyjF?usp=sharing"
MARKER = f"{CACHE_DIR}/._gdown.done"

if not os.path.exists(MARKER):
    import gdown
    print(f"[GDOWN] Downloading folder -> {STAGING}", flush=True)
    t0 = time.time()
    gdown.download_folder(FOLDER_URL, output=STAGING, quiet=False, use_cookies=False)
    print(f"  download done in {time.time()-t0:.1f}s")

    # Auto-detect where the real cache files landed (handles any nesting level)
    anchor_files = {"features_132.csv", "event_num.npy", "labels_8class.csv"}
    found_root = None
    for root, _, files in os.walk(STAGING):
        if anchor_files & set(files):
            found_root = root
            break
    if found_root is None:
        raise RuntimeError(
            f"gdown succeeded but no cache files (looking for {anchor_files}) "
            f"were found under {STAGING}. Check the Drive folder contents."
        )
    print(f"[FLATTEN] cache files found at: {found_root}")

    # Move everything from found_root into CACHE_DIR
    for item in os.listdir(found_root):
        src = os.path.join(found_root, item)
        dst = os.path.join(CACHE_DIR, item)
        if os.path.exists(dst):
            if os.path.isdir(dst): shutil.rmtree(dst)
            else: os.remove(dst)
        shutil.move(src, dst)
    shutil.rmtree(STAGING, ignore_errors=True)

    open(MARKER, "w").write("ok")
    print(f"[GDOWN] total setup time: {time.time()-t0:.1f}s")
else:
    print(f"[GDOWN] cache already present at {CACHE_DIR}")

# ---- Load Stage 1 labels + Stage 2 features/tensors from cache -------------
import numpy as np, pandas as pd
LABELS8 = [
    "benign", "phishing", "honeypot", "rug_pull",
    "address_poisoning", "malicious_mev", "flash_loan_attack",
    "spam_impersonation_token",
]
ATTACK_LABELS = LABELS8[1:]

df = pd.read_csv(f"{CACHE_DIR}/labels_8class.csv", low_memory=False)
N  = len(df)
Y8 = df[["y_" + c for c in LABELS8]].to_numpy(int)
Y7 = Y8[:, 1:]
HAS_BENIGN = int(Y8[:, 0].sum()) > 0

feat_df   = pd.read_csv(f"{CACHE_DIR}/features_132.csv")
corpus_df = pd.read_csv(f"{CACHE_DIR}/static_corpus.csv")
meta_df   = pd.read_csv(f"{CACHE_DIR}/meta_audited.csv", low_memory=False)
OPCODE_SEQS  = np.load(f"{CACHE_DIR}/opcode_seqs.npy")
EVENT_STREAM = np.load(f"{CACHE_DIR}/event_stream.npy")
EVENT_METHOD = np.load(f"{CACHE_DIR}/event_method.npy")
EVENT_NUM    = np.load(f"{CACHE_DIR}/event_num.npy")
assert len(feat_df) == N and len(EVENT_NUM) == N, "cache size mismatch"

# ---- Feature column sets (same as main pipeline) ---------------------------
ALL_FEAT_COLS = [c for c in feat_df.columns if feat_df[c].nunique(dropna=False) > 1]
feat_df = feat_df[ALL_FEAT_COLS].copy()
LOG1P_COLS = [
    c for c in ALL_FEAT_COLS
    if np.min(feat_df[c].to_numpy(dtype=np.float64)) >= 0
    and abs(float(pd.Series(feat_df[c].to_numpy(dtype=np.float64)).skew())) > 2.0
]
STATIC22 = {
    "clean_code_bytes", "n_opcodes", "n_unique_opcodes", "opcode_entropy", "push_ratio",
    "log_ratio", "arith_ratio", "mean_block_len", "branch_density", "sstore_sload_ratio",
    "n_disp_selectors", "n_called_only_selectors", "op_delegatecall_cnt", "op_staticcall_cnt",
    "op_sload_cnt", "op_sstore_cnt", "op_revert_cnt", "disp_erc20_core",
    "disp_pausable_blacklist", "disp_fee_tax_limits", "call_uniswap_router", "call_flash_callbacks",
}
BD_110_COLS = [c for c in ALL_FEAT_COLS if c not in STATIC22]
LOG_110     = [c for c in BD_110_COLS if c in LOG1P_COLS]

# ---- Run configuration: single seed for now --------------------------------
SEED, SEEDS, N_FOLDS = 42, [42], 5
IS_FULL_DATASET = N >= 5000
MAX_OP_LEN      = OPCODE_SEQS.shape[1]
MAX_EVENTS      = EVENT_STREAM.shape[1]

# ---- Stage 3: Union-Find clone groups + clone-grouped 5-fold ---------------
from iterstrat.ml_stratifiers import MultilabelStratifiedKFold

GROUPS_PATH = f"{CACHE_DIR}/groups.npy"
if os.path.exists(GROUPS_PATH):
    GROUPS = np.load(GROUPS_PATH)
else:
    def _build(df_in):
        p = {}
        def find(x):
            if x not in p: p[x] = x
            while p[x] != x: p[x] = p[p[x]]; x = p[x]
            return x
        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb: p[ra] = rb
        for idx, row in df_in.iterrows():
            node = f"r:{idx}"; find(node)
            for t, c in [
                ("code", "effective_code_group"),
                ("cre",  "creator"),
                ("imp",  "impl_addr"),
                ("eip",  "eip1167_target"),
            ]:
                v = row.get(c)
                if pd.notna(v) and str(v).strip():
                    union(node, f"{t}:{str(v).strip().lower()}")
        return pd.factorize(pd.Series([find(f"r:{i}") for i in range(len(df_in))]))[0].astype(int)
    GROUPS = _build(meta_df)
    np.save(GROUPS_PATH, GROUPS)

SP = f"{SPLIT_DIR}/cv_grouped_seed{SEED}.json"
if os.path.exists(SP):
    FOLDS = json.load(open(SP))
else:
    uniq   = np.unique(GROUPS)
    g_rows = {gi: np.where(GROUPS == gid)[0].tolist() for gi, gid in enumerate(uniq)}
    g_Y8   = np.array([(Y8[g_rows[gi]].sum(0) > 0).astype(int) for gi in range(len(uniq))])
    mskf   = MultilabelStratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    FOLDS = []
    for fn, (tv, te) in enumerate(mskf.split(np.zeros(len(uniq)), g_Y8)):
        FOLDS.append({
            "fold":     fn,
            "trainval": sorted([r for gi in tv for r in g_rows[gi]]),
            "test":     sorted([r for gi in te for r in g_rows[gi]]),
        })
    json.dump(FOLDS, open(SP, "w"))

print(f"\n[DATA]    N={N:,} | features={len(ALL_FEAT_COLS)} "
      f"({len(BD_110_COLS)} b+d, {len(ALL_FEAT_COLS)-len(BD_110_COLS)} static)")
print(f"[DATA]    events_len={MAX_EVENTS} | opcode_len={MAX_OP_LEN} | HAS_BENIGN={HAS_BENIGN}")
print(f"[STAGE 3] groups={len(np.unique(GROUPS)):,} | {N_FOLDS}-fold splits ready for seed={SEED}")

# ---- Resumable status ------------------------------------------------------
have_cls  = sorted(f for f in os.listdir(PRED_CLS_DIR)  if f.endswith(".npz"))
have_deep = sorted(f for f in os.listdir(PRED_DEEP_DIR) if f.endswith(".npz"))
print(f"[RESUME]  Classical preds already cached: {len(have_cls)}/{N_FOLDS}  {have_cls}")
print(f"[RESUME]  Deep      preds already cached: {len(have_deep)}/{N_FOLDS}  {have_deep}")
print("\n[OK] CELL 1 READY -- variables for later cells are in memory.")
