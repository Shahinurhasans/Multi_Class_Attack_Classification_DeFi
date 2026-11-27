# Dataset v2, step 2: honeypot (failed-sell rule) + rug pull (liquidity-removal rule) on Uniswap V2 / SushiSwap
# Paste into one Kaggle notebook cell. Settings: Internet = On.
# One scan of token_transfers 2020-01 .. 2026-01 (dry run printed first, hard cap 800 GB).
# Output: /kaggle/working/v2_dex_candidates.csv
#
# Rules (per pool, project token = the non-base side; pools launched 2020-01-01 .. 2025-12-31):
#   honeypot : buyers >= 10 and sellers (excluding liquidity providers and the token contract) <= max(1, 2% of buyers)
#   rug_pull : buyers >= 10, >= 90% of minted liquidity burned within 30 days of launch, after the first buy,
#              and NOT honeypot (selling worked; mechanism precedence: blocked sells -> honeypot)

import warnings
import pandas as pd
from google.cloud import bigquery

warnings.filterwarnings("ignore", message="BigQuery Storage module not found")
client = bigquery.Client()
DS = "bigquery-public-data.crypto_ethereum"
CAP = 800 * 1024**3
Z = "0x0000000000000000000000000000000000000000"
BASE = ("'0xc02aaa39b223fe8d0a0e5c4f27ead9083c756cc2',"   # WETH
        "'0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48',"   # USDC
        "'0xdac17f958d2ee523a2206206994597c13d831ec7',"   # USDT
        "'0x6b175474e89094c44da98b954eedeac495271d0f'")   # DAI

SQL = f"""
WITH pairs AS (                      -- Uniswap V2 + SushiSwap pool contracts (their LP tokens)
  SELECT DISTINCT LOWER(address) AS pair
  FROM `{DS}.tokens`
  WHERE symbol IN ('UNI-V2', 'SLP')
),
tt AS (
  SELECT token_address AS tok, from_address AS f, to_address AS t,
         SAFE_CAST(value AS FLOAT64) AS v, block_timestamp AS ts
  FROM `{DS}.token_transfers`
  WHERE DATE(block_timestamp) BETWEEN '2020-01-01' AND '2026-01-31'
),
lp AS (                              -- LP token mints and burns per pool
  SELECT tok AS pair,
         SUM(IF(f = '{Z}' AND t != '{Z}', v, 0)) AS minted,
         SUM(IF(f = tok AND t = '{Z}', v, 0)) AS burned,
         MIN(IF(f = '{Z}' AND t != '{Z}', ts, NULL)) AS first_mint,
         MAX(IF(f = tok AND t = '{Z}', ts, NULL)) AS last_burn,
         COUNT(DISTINCT IF(f = '{Z}' AND t != '{Z}', t, NULL)) AS n_providers,
         ARRAY_AGG(DISTINCT IF(f = '{Z}' AND t != '{Z}', t, NULL) IGNORE NULLS LIMIT 3) AS providers
  FROM tt JOIN pairs ON tt.tok = pairs.pair
  GROUP BY tok
),
moves AS (                           -- project-token flows out of (buy) and into (sell / add liquidity) each pool
  SELECT p.pair, tt.tok AS token, tt.t AS who, 'buy' AS dir, tt.ts, tt.f AS src
  FROM tt JOIN pairs p ON tt.f = p.pair
  WHERE tt.tok NOT IN ({BASE}) AND tt.tok != p.pair
  UNION ALL
  SELECT p.pair, tt.tok, tt.f, 'sell', tt.ts, tt.f
  FROM tt JOIN pairs p ON tt.t = p.pair
  WHERE tt.tok NOT IN ({BASE}) AND tt.tok != p.pair
),
flow AS (
  SELECT pair, token,
         COUNT(DISTINCT IF(dir = 'buy', who, NULL)) AS buyers,
         COUNT(DISTINCT IF(dir = 'sell', who, NULL)) AS senders_to_pool,
         LOGICAL_OR(dir = 'sell' AND src = token) AS contract_sells,
         MIN(IF(dir = 'buy', ts, NULL)) AS first_buy
  FROM moves
  GROUP BY pair, token
),
j AS (
  SELECT f.pair, f.token, l.first_mint, l.last_burn, l.minted, l.burned, l.n_providers,
         ARRAY_TO_STRING(l.providers, ';') AS providers, f.buyers, f.first_buy,
         GREATEST(f.senders_to_pool - l.n_providers - IF(f.contract_sells, 1, 0), 0) AS sellers
  FROM flow f JOIN lp l USING (pair)
  WHERE l.first_mint BETWEEN '2020-01-01' AND '2025-12-31 23:59:59' AND f.buyers >= 10
)
SELECT *,
       EXTRACT(YEAR FROM first_mint) AS year,
       SAFE_DIVIDE(burned, minted) AS burn_ratio,
       CASE
         WHEN sellers <= GREATEST(1, 0.02 * buyers) THEN 'honeypot'
         WHEN minted > 0 AND burned >= 0.9 * minted AND last_burn > first_buy
              AND TIMESTAMP_DIFF(last_burn, first_mint, DAY) <= 30 THEN 'rug_pull'
       END AS category
FROM j
WHERE sellers <= GREATEST(1, 0.02 * buyers)
   OR (minted > 0 AND burned >= 0.9 * minted AND last_burn > first_buy
       AND TIMESTAMP_DIFF(last_burn, first_mint, DAY) <= 30)
"""

dry = client.query(SQL, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
gb = dry.total_bytes_processed / 1024**3
print(f"estimated scan: {gb:.1f} GB")
if gb * 1024**3 > CAP:
    raise SystemExit("estimate above cap; not running -- send this number back")

df = client.query(SQL, job_config=bigquery.QueryJobConfig(maximum_bytes_billed=CAP)).to_dataframe()
df.to_csv("/kaggle/working/v2_dex_candidates.csv", index=False)
print("rows:", len(df))

print("\nCandidates by category and launch year:")
print(pd.crosstab(df.category, df.year, margins=True).to_string())

# operator concentration: one liquidity provider launching many scams = near-duplicates
df["operator"] = df.providers.fillna("").str.split(";").str[0]
per_op = df.groupby(["category", "operator"]).size()
print("\nTokens per operator (liquidity provider):")
print(per_op.groupby(level=0).describe()[["count", "mean", "50%", "max"]].to_string())

capped = df.groupby(["category", "operator"], group_keys=False).apply(lambda g: g.head(20))
print("\nAfter the diversity cap (max 20 per operator), by launch year:")
print(pd.crosstab(capped.category, capped.year, margins=True).to_string())

# overlap with step-1 bytecode clones, if that output is still in this session
try:
    cl = pd.read_csv("/kaggle/working/clone_candidates.csv")
    hp = set(cl.loc[(~cl.is_seed) & (cl.clone_of != "ponzi"), "address"])
    m = df[df.token.isin(hp)]
    print(f"\nStep-1 honeypot clones confirmed by the rules: {len(m)} of {len(hp)}")
    print(pd.crosstab(m.category, m.year).to_string())
except FileNotFoundError:
    print("\n(step-1 clone_candidates.csv not in this session; overlap will be computed locally)")

print("\nDone. Download /kaggle/working/v2_dex_candidates.csv and send the printed tables.")
