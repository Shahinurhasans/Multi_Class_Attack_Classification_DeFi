"""Merge BigQuery candidates and curated lists into one multi-label address CSV for collection.

usage: python build_etherscan_candidates.py
input : RAW_DATASET/published_candidates.csv  (from kaggle_export_published_rules.py: rug_pull, malicious_mev,
                                               address_poisoning, spam_impersonation_token)
        RAW_DATASET/bigquery_candidates.csv   (from kaggle_export_addresses.py: honeypot, Benign, flash_loan_attack)
        RAW_DATASET/daas_profit_sharing_contracts.log  (He et al., IMC 2025 drainer dataset: phishing)
        RAW_DATASET/dataset_v2_provenance.csv  (curated phishing / flash / MEV / exploit rows)
        RAW_DATASET/clone_candidates.csv       (bytecode clones of known honeypots, raises honeypot evidence)
        master_dataset_final_8class.csv        (v1 labels, optional: used only to drop contested addresses)
output: RAW_DATASET/etherscan_candidates.csv
        address, class_name, class_id, labels, num_labels, year, evidence, source, priority,
        y_phishing, y_honeypot, y_rug_pull, y_address_poisoning, y_malicious_mev,
        y_flash_loan_attack, y_spam_impersonation_token, y_exploit_contract

Multi-label design:
  - Benign = all 8 binary attack labels are 0 (labels="Benign", num_labels=0).
  - Genuine attack-vs-attack overlaps (e.g., honeypot + rug_pull, spam_impersonation_token + address_poisoning)
    are KEPT as multi-label vectors instead of being dropped.
  - False-positive / contradictory overlaps (Benign vs Attack, rule-only MEV on tokens/routers,
    v1-vs-v2 Benign disagreements, victim protocols) are still resolved or dropped.
  - Each address appears once, assigned a primary sampling bucket (class_name / class_id) by specificity
    so the collector can still sample balanced pools across all 9 buckets while preserving all active labels.
"""
import csv
import hashlib
import os
import re
from collections import Counter, defaultdict

RAW = r"D:/DEFI____FINAL/DATASET/RAW_DATASET"   # local folder; on Kaggle leave it as is, files are found by name
LOCAL = os.path.isdir(RAW)
OUT = os.path.join(RAW if LOCAL else "/kaggle/working", "etherscan_candidates.csv")


def find(name):
    """RAW_DATASET locally; on Kaggle, wherever the file sits under /kaggle/working or /kaggle/input."""
    if LOCAL and os.path.exists(os.path.join(RAW, name)):
        return os.path.join(RAW, name)
    for top in ("/kaggle/working", "/kaggle/input"):
        for root, _, files in os.walk(top):
            if name in files:
                return os.path.join(root, name)
    raise SystemExit(f"cannot find {name}: put it in {RAW} or attach it to the Kaggle notebook (Add Input)")


YEARS = list(range(2020, 2026))
MAX_PER_CLASS = 12000      # candidates kept per primary bucket (about 6x the target)

CLASSES = {"Benign": 0, "phishing": 1, "honeypot": 2, "rug_pull": 3, "address_poisoning": 4,
           "malicious_mev": 5, "flash_loan_attack": 6, "spam_impersonation_token": 7, "exploit_contract": 8}
ATTACK_CLASSES = ["phishing", "honeypot", "rug_pull", "address_poisoning",
                  "malicious_mev", "flash_loan_attack", "spam_impersonation_token", "exploit_contract"]
TARGET = {"Benign": 1900, "phishing": 1850, "honeypot": 1700, "rug_pull": 1870, "address_poisoning": 1800,
          "malicious_mev": 1700, "flash_loan_attack": 1690, "spam_impersonation_token": 1770, "exploit_contract": 543}
# primary sampling bucket order (most specific first); all active attack labels are still kept in `labels` and `y_*`
PRIORITY = ["exploit_contract", "flash_loan_attack", "malicious_mev", "phishing", "address_poisoning",
            "honeypot", "rug_pull", "spam_impersonation_token", "Benign"]
CURATED = ("phishing", "flash_loan_attack", "malicious_mev", "exploit_contract")
# rule-only hits that are also tokens or widely used contracts are rule artefacts, not attackers: a tax token
# receives fees from its pool and swaps them back, a router is called by hundreds of wallets, and a token with
# a popular symbol that is widely used over a long period is independent (Gao et al.'s third false-positive check)
V1_MASTER = r"C:/Users/Shahinur/Downloads/master_dataset_final_8class.csv"
V1_NAMES = {0: "Benign", 1: "phishing", 2: "rug_pull", 3: "ponzi", 4: "flash_loan_attack", 5: "malicious_mev",
            6: "exploit_contract", 7: "honeypot"}
YIELDS_TO = {"malicious_mev": {"honeypot", "rug_pull", "spam_impersonation_token", "address_poisoning", "Benign"},
             "spam_impersonation_token": {"Benign"}}


def fabricated(a):
    h = a[2:].lstrip('0')
    return bool(re.search(r'0{12,}$|0{16,}|f{14,}|(.)\1{11,}', h)
                or 'aabbccddeeff' in h or '0123456789abcdef' in h or 'fedcba9876543210' in h
                or re.search(r'6101000a|600055|60ff0a|ff7f0000|b68fb921f7aa6aff|85514ff7f|cafecafe', h))


def ok(a):
    return bool(re.fullmatch(r'0x[0-9a-f]{40}', a)) and int(a, 16) > 0xffff and not fabricated(a)


def year_of(v):
    try:
        y = int(float(v))
    except (TypeError, ValueError):
        return 0
    return y if y in YEARS else 0


def evidence_bq(cls, rule, strength, a):
    if cls == "honeypot":
        if a in clone_hp:
            return "A: DEX honeypot rule + bytecode clone of a known honeypot"
        return "B: DEX honeypot rule, no seller ever" if strength >= 1e6 else "C: DEX honeypot rule"
    if cls == "rug_pull":
        return "B: 1-day rug pull (Cernera et al. 2023)"
    if cls == "spam_impersonation_token":
        return "B: identical to a top-100 token (Gao et al. 2020)" if strength >= 1 \
            else "C: combines a top-100 symbol (Gao et al. 2020)"
    if cls == "malicious_mev":
        return "B: sandwich heuristics (Qin et al. 2022)"
    if cls == "address_poisoning":
        return "B: poisoning criteria (Tsuchiya et al. 2025)"
    if cls == "flash_loan_attack":
        return "B: one-shot flash-loan borrower (<=24h deploy, <=3 txs)"
    return f"B: {cls} rule"


# ---------------------------------------------------------------- inputs
clone_hp = set()
for r in csv.DictReader(open(find("clone_candidates.csv"))):
    if r["clone_of"] != "ponzi":
        clone_hp.add(r["address"].strip().lower())

cands = defaultdict(dict)          # address -> class -> (year, evidence, source, strength)
SOURCES = {"published_candidates.csv": ("rug_pull", "malicious_mev", "address_poisoning", "spam_impersonation_token"),
           "bigquery_candidates.csv": ("honeypot", "Benign", "flash_loan_attack")}   # other classes used replaced rules
# a poisoning token only counts as counterfeit if its name or symbol copies a top token (the Gao list); the export
# calls every token outside its authentic list counterfeit, which gave 4.6x the contracts Tsuchiya et al. report
gao = {r["address"].strip().lower() for r in csv.DictReader(open(find("published_candidates.csv"), encoding="utf-8"))
       if r["class_name"] == "spam_impersonation_token"}
n_not_counterfeit = 0
for name, keep in SOURCES.items():
    seen = set()
    for r in csv.DictReader(open(find(name), encoding="utf-8")):
        a, cls = r["address"].strip().lower(), r["class_name"]
        seen.add(cls)
        if cls not in keep or not ok(a):
            continue
        if cls == "address_poisoning" and r["rule"].endswith("counterfeit token") and a not in gao:
            n_not_counterfeit += 1
            continue
        s = float(r["strength"] or 0)
        cands[a][cls] = (year_of(r["year"]), evidence_bq(cls, r["rule"], s, a), "bigquery: " + r["rule"], s)
    if set(keep) - seen:       # an incomplete export must not silently empty a class
        raise SystemExit(f"{name} has no rows for {sorted(set(keep) - seen)}: finish the export and download it again")

print(f"poisoning tokens dropped, name or symbol copies no top token: {n_not_counterfeit:,}")

DAAS = "DaaS_dataset (He et al., IMC 2025): profit-sharing contract"
n_daas = 0
for line in open(find("daas_profit_sharing_contracts.log"), encoding="utf-8"):
    a = line.strip().lower()
    if re.fullmatch(r"0x[0-9a-f]{40}", a):     # published list: the fabricated-address filter does not apply
        cands[a]["phishing"] = (0, "B: published drainer dataset (He et al. 2025)", DAAS, 1e7)
        n_daas += 1
print(f"DaaS drainer contracts read: {n_daas:,}")

n_v1_mev_only = 0
n_v1_flash_dropped = 0
for r in csv.DictReader(open(find("dataset_v2_provenance.csv"), encoding="utf-8")):
    a, cls = r["address"].strip().lower(), r["class_name"]
    if cls not in CURATED or not ok(a):
        continue
    y = year_of(r["activity_year"])
    if cls in cands.get(a, {}):    # curated list and on-chain rule agree
        by, ev, bsrc, s = cands[a][cls]
        if r["evidence"][:1] == "C":   # an inherited v1 label is unaudited, so it adds nothing to the rule's evidence
            cands[a][cls] = (by or y, ev, f"{r['source']} | {bsrc}", s)
        else:
            cands[a][cls] = (by or y, "A: curated list + on-chain rule", f"{r['source']} | {bsrc}", s + 1e7)
    elif cls == "malicious_mev":   # a v1 label with no sandwich under Qin's heuristics is no evidence of harmful MEV;
        n_v1_mev_only += 1         # these rows included DEX pools (UniswapV2Pair), none of which the Qin rule flags
    elif cls == "flash_loan_attack" and r["evidence"][:1] == "C":
        # inherited v1 flash_loan_attack labels include victim protocols & tokens (CRV, crvUSD, Pendle, etc.);
        # keep only curated Evidence-B rows plus BigQuery one-shot flash-loan borrowers
        n_v1_flash_dropped += 1
    else:
        cands[a][cls] = (y, r["evidence"], r["source"], 1e7)   # curated rows go ahead of rule-only rows

print(f"v1 malicious_mev labels dropped, no sandwich under Qin's heuristics: {n_v1_mev_only:,}")
print(f"v1 flash_loan_attack labels dropped (victim/protocol contamination): {n_v1_flash_dropped:,}")

v1 = {}
try:
    v1_path = V1_MASTER if os.path.exists(V1_MASTER) else find("master_dataset_final_8class.csv")
    for r in csv.DictReader(open(v1_path, encoding="utf-8-sig")):
        v1[r["address"].strip().lower()] = V1_NAMES.get(int(r["label"]))
except SystemExit:
    print("v1 master not found: contested-label check skipped")

# ---------------------------------------------------------------- multi-label resolution per address
pool = defaultdict(list)
conflict = Counter()
combo_counts = Counter()

for a, by_cls in cands.items():
    victim = [c for c in CURATED if c in by_cls and by_cls[c][1][:1] == "C"]
    if victim and "Benign" in by_cls:
        # an inherited v1 attack label on a contract hundreds of wallets use is the exploited protocol
        # (e.g. DIGG, alUSD), not the attacker; it is neither attack nor benign, so it is left out
        conflict[f"dropped: v1 {victim[0]} label on a widely used contract (victim)"] += 1
        continue
    for weak, stronger in YIELDS_TO.items():
        if weak in by_cls and by_cls[weak][3] < 1e7 and stronger & by_cls.keys():   # curated rows never yield
            conflict[f"{weak} rule dropped (address is {'/'.join(sorted(stronger & by_cls.keys()))})"] += 1
            by_cls = {c: v for c, v in by_cls.items() if c != weak}
    if not by_cls:
        continue

    # Benign cannot co-exist with any attack label: drop Benign if any attack remains
    attack_labels = [c for c in ATTACK_CLASSES if c in by_cls]
    if attack_labels and "Benign" in by_cls:
        conflict[f"Benign dropped (also {'|'.join(attack_labels)})"] += 1
        by_cls = {c: v for c, v in by_cls.items() if c != "Benign"}

    is_benign = len(attack_labels) == 0
    primary_cls = next(c for c in PRIORITY if c in by_cls)

    old = v1.get(a)
    has_daas = any(DAAS in v[2] for v in by_cls.values())
    if old and is_benign != (old == "Benign") and not has_daas:   # published list outranks v1
        # v1 and v2 disagree on attack vs benign: contested, so it is in neither
        conflict[f"dropped: v2 {primary_cls} but v1 {old}"] += 1
        continue

    y, ev, src, s = by_cls[primary_cls]
    # Combine sources if multi-label so provenance of every active label is preserved
    if len(attack_labels) > 1:
        ev = min(by_cls[c][1] for c in attack_labels)   # best evidence level (A < B < C)
        src = " || ".join(f"[{c}] {by_cls[c][2]}" for c in attack_labels)
        combo_counts["|".join(attack_labels)] += 1

    label_str = "|".join(attack_labels) if attack_labels else "Benign"
    pool[primary_cls].append((a, y, ev, src, s, attack_labels, label_str))


# ---------------------------------------------------------------- priority order inside each primary bucket
def tiebreak(a):
    return hashlib.sha256(a.encode()).hexdigest()   # deterministic shuffle


rows = []
for cls, items in pool.items():
    ordered = []
    for level in "ABC":
        by_year = defaultdict(list)
        for it in items:
            if it[2][:1] == level:
                by_year[it[1]].append(it)
        for y in by_year:
            if cls == "Benign":        # strength is popularity here; ordering by it would bias benign
                by_year[y].sort(key=lambda it: tiebreak(it[0]))   # towards the busiest contracts
            else:
                by_year[y].sort(key=lambda it: (-it[4], tiebreak(it[0])))
        queues = [by_year[y] for y in YEARS + [0] if by_year.get(y)]
        while queues:                                # years take turns
            for q in queues:
                ordered.append(q.pop(0))
            queues = [q for q in queues if q]
    for rank, (a, y, ev, src, s, attack_labels, label_str) in enumerate(ordered[:MAX_PER_CLASS], 1):
        multi_hot = [1 if c in attack_labels else 0 for c in ATTACK_CLASSES]
        rows.append((a, cls, CLASSES[cls], label_str, len(attack_labels), y or "", ev, src, rank, *multi_hot))

rows.sort(key=lambda r: (r[2], r[8]))
header = ["address", "class_name", "class_id", "labels", "num_labels", "year", "evidence", "source", "priority"] + \
         [f"y_{c}" for c in ATTACK_CLASSES]
with open(OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(header)
    w.writerows(rows)

# ---------------------------------------------------------------- report
cnt = Counter(r[1] for r in rows)
ev = defaultdict(Counter)
yr = defaultdict(Counter)
label_pos = Counter()
kept_combos = Counter()
for r in rows:
    ev[r[1]][r[6][:1]] += 1
    yr[r[1]][r[5] or "undated"] += 1
    if r[4] > 1:
        kept_combos[r[3]] += 1
    for i, c in enumerate(ATTACK_CLASSES):
        if r[9 + i] == 1:
            label_pos[c] += 1

cols = YEARS + ["undated"]
print(f"{'id':>3} {'primary_bucket':26}{'cands':>7}{'pos_lbl':>8}{'target':>8}   A/B/C        " + "".join(f"{c:>8}" for c in cols))
for cls, cid in CLASSES.items():
    n = cnt.get(cls, 0)
    pos = n if cls == "Benign" else label_pos[cls]
    flag = "" if n >= 2 * TARGET[cls] else "  <- thin"
    abc = "/".join(str(ev[cls][k]) for k in "ABC")
    print(f"{cid:>3} {cls:26}{n:>7}{pos:>8}{TARGET[cls]:>8}   {abc:12} "
          + "".join(f"{yr[cls][c] or '':>8}" for c in cols) + flag)

multi_n = sum(1 for r in rows if r[4] > 1)
print(f"\nrows: {len(rows):,}   multi-label rows (>=2 attacks): {multi_n:,}   written: {OUT}")
print("\ntop kept multi-label combinations (in final CSV):")
for k, n in kept_combos.most_common(12):
    print(f"  {n:>6}  {k}")
print("\nfalse-positive / Benign conflicts dropped:")
for k, n in conflict.most_common(15):
    print(f"  {n:>6}  {k}")
