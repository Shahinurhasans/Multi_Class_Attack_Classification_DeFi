# Attack-type census, 2018-2026, from on-chain rules (BigQuery has no attack labels).
# Paste into one Kaggle notebook cell. Settings: Internet = On.
# Every query is dry-run first and must fit the remaining budget. Expected total: ~100 GB.
# Output: /kaggle/working/attack_census.csv
#
# scope "full year"   : counted over the whole year (cheap tables)
# scope "sample week" : counted over 1-7 June of that year (expensive tables); compare years, not totals
# Label-based types (phishing, drainers, exploits, heists, ponzi, honeypot contracts) come from external
# lists, not from this script.

import warnings
import pandas as pd
from google.cloud import bigquery

warnings.filterwarnings("ignore", message="BigQuery Storage module not found")
client = bigquery.Client()
DS = "bigquery-public-data.crypto_ethereum"
YEARS = list(range(2018, 2027))
BUDGET_GB = 150            # total for this notebook
PER_QUERY_GB = 40          # hard cap per query
spent = 0.0
rows = []                  # (attack_type, metric, scope, year, value)


def run(label, sql):
    """Dry-run, check budget, then run with a hard byte cap. Returns a DataFrame or None."""
    global spent
    try:
        est = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
        gb = est.total_bytes_processed / 1024**3
    except Exception as e:
        print(f"[{label}] dry run failed: {str(e)[:300]}")
        return None
    if gb > PER_QUERY_GB or spent + gb > BUDGET_GB:
        print(f"[{label}] skipped: {gb:.1f} GB (spent {spent:.1f} of {BUDGET_GB} GB)")
        return None
    try:
        cfg = bigquery.QueryJobConfig(maximum_bytes_billed=int(PER_QUERY_GB * 1024**3))
        df = client.query(sql, job_config=cfg).to_dataframe()
    except Exception as e:
        print(f"[{label}] failed: {str(e)[:300]}")
        return None
    spent += gb
    print(f"[{label}] {gb:.1f} GB  (total {spent:.1f} GB)")
    return df


def week(y):
    return f"'{y}-06-01'", f"'{y}-06-07'"


OFFICIAL = {  # symbol -> official contract (counterfeits reuse the symbol)
    "USDT": "0xdac17f958d2ee523a2206206994597c13d831ec7", "USDC": "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48",
    "DAI": "0x6b175474e89094c44da98b954eedeac495271d0f", "WETH": "0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2",
    "WBTC": "0x2260fac5e5542a773aa44fbcfedf7c193bc2c599", "UNI": "0x1f9840a85d5af5bf1d1762f925bdaddc4201f984",
    "LINK": "0x514910771af9ca656af840dff83e8264ecf986ca", "SHIB": "0x95ad61b0a150d79219dcf64e1e6cc01f0b64c4ce",
    "PEPE": "0x6982508145454ce325ddbe47a25d4ec3d2311933", "MATIC": "0x7d1afa7b718fb893db30a3abc0cfc608aacfebb0",
    "AAVE": "0x7fc66500c84a76ad7e9c93437bfc5ac33e2ddae9", "MKR": "0x9f8f72aa9304c8b593d555f12ef6589cc3a579a2",
    "APE": "0x4d224452801aced8b2f0aebe155379bb5d594381",
}
syms = ",".join(f"'{s}'" for s in OFFICIAL)
offs = ",".join(f"'{a}'" for a in OFFICIAL.values())

# ---------------------------------------------------------------- 1. counterfeit tokens (full year)
df = run("counterfeit tokens", f"""
SELECT EXTRACT(YEAR FROM block_timestamp) AS year, COUNT(DISTINCT LOWER(address)) AS n
FROM `{DS}.tokens`
WHERE UPPER(TRIM(symbol)) IN ({syms}) AND LOWER(address) NOT IN ({offs})
  AND EXTRACT(YEAR FROM block_timestamp) BETWEEN 2018 AND 2026
GROUP BY year""")
if df is not None:
    rows += [("counterfeit token", "token contracts", "full year", int(r.year), int(r.n)) for r in df.itertuples()]

# ---------------------------------------------------------------- 2. scam / spam airdrop tokens (full year)
df = run("scam-named tokens", f"""
SELECT EXTRACT(YEAR FROM block_timestamp) AS year, COUNT(DISTINCT LOWER(address)) AS n
FROM `{DS}.tokens`
WHERE REGEXP_CONTAINS(LOWER(CONCAT(IFNULL(name, ''), ' ', IFNULL(symbol, ''))),
        r'(https?://|www\\.|\\.(com|io|org|net|xyz|app|site|top|vip|finance)\\b|claim|visit|reward|airdrop|voucher)')
  AND EXTRACT(YEAR FROM block_timestamp) BETWEEN 2018 AND 2026
GROUP BY year""")
if df is not None:
    rows += [("scam airdrop token", "token contracts", "full year", int(r.year), int(r.n)) for r in df.itertuples()]

# ---------------------------------------------------------------- 3. address poisoning (sample week, 2022+)
# zero-value USDT/USDC transferFrom(victim -> look-alike), where the look-alike shares the first 4 and last 4
# hex chars with an address the victim really paid in the same window (lower bound)
for y in range(2022, 2027):
    a, b = week(y)
    df = run(f"address poisoning {y}", f"""
WITH tt AS (
  SELECT from_address AS f, to_address AS t, value
  FROM `{DS}.token_transfers`
  WHERE DATE(block_timestamp) BETWEEN {a} AND {b}
    AND token_address IN ('{OFFICIAL["USDT"]}', '{OFFICIAL["USDC"]}')
),
z AS (SELECT f AS victim, t AS fake FROM tt WHERE value = '0' AND f != t),
r AS (SELECT DISTINCT f AS victim, t AS real FROM tt WHERE value != '0'),
look AS (
  SELECT z.victim, z.fake FROM z JOIN r
    ON z.victim = r.victim AND SUBSTR(z.fake, 3, 4) = SUBSTR(r.real, 3, 4)
   AND RIGHT(z.fake, 4) = RIGHT(r.real, 4) AND z.fake != r.real
)
SELECT (SELECT COUNT(*) FROM z) AS zero_transfers,
       COUNT(*) AS lookalike_events, COUNT(DISTINCT fake) AS poisoner_addresses,
       COUNT(DISTINCT victim) AS victims
FROM look""")
    if df is not None and len(df):
        r0 = df.iloc[0]
        rows += [("address poisoning", "poisoner addresses", "sample week", y, int(r0.poisoner_addresses)),
                 ("address poisoning", "victims", "sample week", y, int(r0.victims)),
                 ("address poisoning", "zero-value transfers", "sample week", y, int(r0.zero_transfers))]

# ---------------------------------------------------------------- 4. sandwich attacks (sample week, 2020+)
# same block + pool: bot swap A, victim swap V (other sender, same direction), bot swap C (opposite direction)
V2 = "0xd78ad95fa46c994b6551d0da85fc275fe613ce37657fb8d5e3d130840159d822"
V3 = "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"
for y in range(2020, 2027):
    a, b = week(y)
    df = run(f"sandwich {y}", f"""
WITH sw AS (
  SELECT block_number AS blk, address AS pool, transaction_index AS i, transaction_hash AS h,
         IF(topics[SAFE_OFFSET(0)] = '{V2}',
            SUBSTR(data, 3, 64) != REPEAT('0', 64),                                   -- V2: amount0In > 0
            SUBSTR(data, 3, 1) < '8' AND SUBSTR(data, 3, 64) != REPEAT('0', 64)) AS d -- V3: amount0 > 0
  FROM `{DS}.logs`
  WHERE DATE(block_timestamp) BETWEEN {a} AND {b} AND topics[SAFE_OFFSET(0)] IN ('{V2}', '{V3}')
),
tx AS (
  SELECT `hash` AS h, from_address AS eoa, to_address AS bot
  FROM `{DS}.transactions`
  WHERE DATE(block_timestamp) BETWEEN {a} AND {b}
),
s AS (SELECT sw.*, tx.eoa, tx.bot FROM sw JOIN tx USING (h)),
sand AS (
  SELECT DISTINCT fa.h AS front, bc.h AS back, fa.bot, fa.eoa
  FROM s fa
  JOIN s bc ON fa.blk = bc.blk AND fa.pool = bc.pool AND fa.bot = bc.bot AND fa.eoa = bc.eoa
           AND bc.i > fa.i AND fa.d != bc.d
  JOIN s v  ON v.blk = fa.blk AND v.pool = fa.pool AND v.i > fa.i AND v.i < bc.i
           AND v.d = fa.d AND v.eoa != fa.eoa
)
SELECT COUNT(*) AS sandwiches, COUNT(DISTINCT bot) AS bot_contracts, COUNT(DISTINCT eoa) AS bot_eoas
FROM sand""")
    if df is not None and len(df):
        r0 = df.iloc[0]
        rows += [("sandwich MEV", "bot contracts", "sample week", y, int(r0.bot_contracts)),
                 ("sandwich MEV", "bot EOAs", "sample week", y, int(r0.bot_eoas)),
                 ("sandwich MEV", "sandwiches", "sample week", y, int(r0.sandwiches))]

# ---------------------------------------------------------------- 5. mixer deposits (sample week, context only)
TORNADO = ("'0x12d66f87a04a9e220743712ce6d9bb1b5616b8fc','0x47ce0c6ed5b0ce3d3a51fdb1c52dc66a7c3c2936',"
           "'0x910cbd523d972eb0a6f4cae4618ad62622b39dbf','0xa160cdab225685da1d56aa342ad8841c3b53f291'")
for y in range(2019, 2027):
    a, b = week(y)
    df = run(f"tornado deposits {y}", f"""
SELECT COUNT(*) AS deposits, COUNT(DISTINCT from_address) AS depositors
FROM `{DS}.transactions`
WHERE DATE(block_timestamp) BETWEEN {a} AND {b} AND to_address IN ({TORNADO}) AND value > 0""")
    if df is not None and len(df):
        rows += [("mixer deposits (context)", "depositor addresses", "sample week", y, int(df.iloc[0].depositors))]

# ---------------------------------------------------------------- 6. step-2 rules, if that output is here
try:
    dex = pd.read_csv("/kaggle/working/v2_dex_candidates.csv")
    for (cat, y), n in dex.groupby(["category", "year"]).size().items():
        rows.append((f"{cat} (DEX rule)", "tokens", "full year", int(y), int(n)))
except FileNotFoundError:
    print("(step-2 v2_dex_candidates.csv not in this session; honeypot/rug rows omitted)")

# ---------------------------------------------------------------- summary
out = pd.DataFrame(rows, columns=["attack_type", "metric", "scope", "year", "value"])
out.to_csv("/kaggle/working/attack_census.csv", index=False)
table = out.pivot_table(index=["attack_type", "metric", "scope"], columns="year", values="value", aggfunc="sum")
table = table.reindex(columns=[y for y in YEARS if y in table.columns])
pd.set_option("display.width", 250)
print("\nATTACK CENSUS (rule-based), 2018-2026")
print(table.fillna("").to_string())
print(f"\nTotal scanned: {spent:.1f} GB. Download /kaggle/working/attack_census.csv and send the table.")
