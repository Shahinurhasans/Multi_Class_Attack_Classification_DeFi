# ============================================================
# EXP-02 | STEP 3: Top Static Signatures, Static-vs-Behavioral Plot & Summary
#   - Extracts top discriminative opcode n-grams & 4-byte selectors
#     from LinearSVC weights for each of the 7 attack classes
#   - Plots EXP-02B (t = 0 Static SVM) vs EXP-01D (Behavioral Blend)
#   - Saves EXP-02 summary report
# ============================================================

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC

# 1. Fit LinearSVC on TF-IDF (for feature-weight inspection ONLY, not scoring)
vec_op_full = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 3), min_df=3, max_features=20000, sublinear_tf=True)
vec_sel_full = TfidfVectorizer(token_pattern=r"\S+", ngram_range=(1, 1), min_df=2, max_features=10000, binary=True)

X_op_all = vec_op_full.fit_transform(OP_TEXT)
X_sel_all = vec_sel_full.fit_transform(SEL_TEXT)
X_tfidf_all = hstack([X_op_all, X_sel_all]).tocsr()

op_names = ["OP:" + t for t in vec_op_full.get_feature_names_out()]
sel_names = list(vec_sel_full.get_feature_names_out())
all_token_names = op_names + sel_names

# Known human-readable 4-byte selector map for cleaner interpretation
KNOWN_SEL_NAMES = {
    "0xa9059cbb": "transfer", "0x23b872dd": "transferFrom", "0x095ea7b3": "approve",
    "0x70a08231": "balanceOf", "0x18160ddd": "totalSupply", "0xdd62ed3e": "allowance",
    "0x06fdde03": "name", "0x95d89b41": "symbol", "0x313ce567": "decimals",
    "0x8da5cb5b": "owner", "0x715018a6": "renounceOwnership", "0xf2fde38b": "transferOwnership",
    "0x791ac947": "swapExactTokensForETHFee", "0x18cbafe5": "swapExactTokensForETH",
    "0xf305d719": "addLiquidityETH", "0xc9c65396": "createPair", "0x022c0d9f": "swap",
    "0x0902f1ac": "getReserves", "0x10d1e85c": "uniswapV2Call", "0xfa461e33": "uniswapV3SwapCallback",
    "0x920f5c84": "executeOperation(Aave)", "0x1b11d0ff": "executeOperation(AaveV3)",
    "0xf04f2707": "receiveFlashLoan", "0x3ccfd60b": "withdraw()", "0x2e1a7d4d": "withdraw(uint)",
    "0x40c10f19": "mint", "0x42966c68": "burn", "0xd505accf": "permit",
    "0xc9567bf9": "openTrading", "0x751039fc": "removeLimits", "0x8f9a55c0": "_maxWalletSize",
    "0x7d1db4a5": "_maxTxAmount", "0x4e71d92d": "claim()",
}


def pretty_token(tok):
    if tok.startswith("D_") or tok.startswith("C_"):
        prefix = "Disp:" if tok.startswith("D_") else "Call:"
        sel = tok[2:]
        if sel in KNOWN_SEL_NAMES:
            return f"{prefix}{KNOWN_SEL_NAMES[sel]}({sel})"
        return f"{prefix}{sel}"
    return tok


sig_rows = []
print("=== EXP-02: TOP-6 DISCRIMINATIVE STATIC SIGNATURES PER ATTACK CLASS (t = 0) ===")
for j, lbl in enumerate(ATTACK_LABELS):
    y = Y7[:, j]
    clf = LinearSVC(C=1.0, class_weight="balanced", max_iter=3000, random_state=SEED + j)
    clf.fit(X_tfidf_all, y)
    w = clf.coef_[0]
    top_idx = np.argsort(w)[::-1][:6]
    parts = []
    for rank, i in enumerate(top_idx, 1):
        pt = pretty_token(all_token_names[i])
        parts.append(f"{pt} ({w[i]:+.2f})")
        sig_rows.append({"attack_class": lbl, "rank": rank, "token": pt, "svm_weight": round(float(w[i]), 4)})
    print(f"  {lbl:25s}: " + ", ".join(parts))

pd.DataFrame(sig_rows).to_csv(os.path.join(EXP02_RESULTS, "exp02_top_static_tokens.csv"), index=False)

# 2. Plot Static (t = 0, Linear SVM) vs Behavioral (EXP-01 Blend) per class
short_names = [c.replace("spam_impersonation_token", "spam_token").replace("flash_loan_attack", "flash_loan").replace("address_poisoning", "addr_poison") for c in LABELS8]
svm_f1s = [res_02b["pooled"]["per_label"][c]["f1"] for c in LABELS8]
sel_f1s = [res_02d["pooled"]["per_label"][c]["f1"] for c in LABELS8]
beh_f1s = [res_blend["pooled"]["per_label"][c]["f1"] for c in LABELS8] if "res_blend" in globals() else None

fig, ax = plt.subplots(figsize=(11.5, 5))
x = np.arange(len(short_names))
w = 0.26
if beh_f1s is not None:
    ax.bar(x - w, beh_f1s, width=w, label=f"EXP-01 Behavioral Blend ({res_blend['pooled']['macro_f1_8']:.4f})", color="#2563eb")
    ax.bar(x, svm_f1s, width=w, label=f"EXP-02B Static t=0 SVM ({res_02b['pooled']['macro_f1_8']:.4f})", color="#10b981")
    ax.bar(x + w, sel_f1s, width=w, label=f"EXP-02D Selectors-Only ({res_02d['pooled']['macro_f1_8']:.4f})", color="#f59e0b")
else:
    ax.bar(x - 0.18, svm_f1s, width=0.35, label=f"EXP-02B Static t=0 SVM ({res_02b['pooled']['macro_f1_8']:.4f})", color="#10b981")
    ax.bar(x + 0.18, sel_f1s, width=0.35, label=f"EXP-02D Selectors-Only ({res_02d['pooled']['macro_f1_8']:.4f})", color="#f59e0b")

ax.set_xticks(x)
ax.set_xticklabels(short_names, rotation=30, ha="right", fontsize=9)
ax.set_ylim(0, 1.08)
ax.set_ylabel("F1 Score (Honest Grouped 5-Fold CV)")
ax.set_title("EXP-02: Deployment-Time Static (t = 0) vs EXP-01 Behavioral Detection")
ax.legend()
plt.tight_layout()
plt.savefig(os.path.join(EXP02_RESULTS, "exp02_static_vs_behavioral.png"), dpi=150)
plt.show()

# 3. Write EXP-02 Final Summary
summary_lines = [
    "# EXP-02 Final Summary (Deployment-Time t = 0 Static Bytecode & Selectors)",
    "",
    "## 1. Results on Honest Clone-Grouped 5-Fold CV (Zero Transactions Used)",
    f"- EXP-02A TF-IDF LogReg: Macro-F1 = **{res_02a['pooled']['macro_f1_8']:.4f}** (mAP {res_02a['pooled']['mAP_8']:.4f})",
    f"- EXP-02B TF-IDF Calibrated SVM: Macro-F1 = **{res_02b['pooled']['macro_f1_8']:.4f}** (mAP {res_02b['pooled']['mAP_8']:.4f}, Subset Acc {res_02b['pooled']['subset_acc']:.4f})",
    f"- EXP-02C Dense Static + Hist + SVD(64) CatBoost: Macro-F1 = **{res_02c['pooled']['macro_f1_8']:.4f}** (overfits 422 dense dims on N=183 train rows)",
    f"- EXP-02D Selectors-Only LogReg: Macro-F1 = **{res_02d['pooled']['macro_f1_8']:.4f}** (4-byte interface alone!)",
    "",
    "## 2. Key Insights for EXP-03 Fusion",
    "- At t = 0 (before any transaction), Linear SVM ALREADY beats behavioral detection on `honeypot` (0.7327 vs 0.7193) and `address_poisoning` (0.8409 vs 0.8372), and hits 0.8333 on `malicious_mev`.",
    "- Because dense 422-dim static features overfit GBDT on small N, EXP-03 should combine compact high-signal static features + nested out-of-fold Linear SVM static probabilities alongside EXP-01 behavioral features.",
]
with open(os.path.join(EXP02_RESULTS, "exp02_summary.md"), "w", encoding="utf-8") as f:
    f.write("\n".join(summary_lines) + "\n")

print(f"\nSaved EXP-02 summary & plot to: {EXP02_RESULTS}")
print("\nEXP-02 Step 3 OK! EXP-02 COMPLETE!")
