# Dataset v2 cost planner: DRY RUNS ONLY (free, nothing counts toward the Kaggle quota)
# Paste into one Kaggle notebook cell. Settings: Internet = On.

import warnings
from google.cloud import bigquery

warnings.filterwarnings("ignore", message="BigQuery Storage module not found")
client = bigquery.Client()
DS = "bigquery-public-data.crypto_ethereum"
START, END = "2020-01-01", "2025-12-31"

# Uniswap V2 pair events (topic0)
UNIV2_BURN = "0xdccd412f0b1252819cb1fd330b93224ca42612892bb3f4f789976e6d81936496"
UNIV2_SWAP = "0xd78ad95fa46c994b6551d0da85fc275fe613ce37657fb8d5e3d130840159d822"
UNIV3_SWAP = "0xc42079f94a6350d7e6235f29174924f928cc2ac818eb64fed8004e115fbcca67"
SAMPLE = "'0x9008d19f58aabd9ed0d60971565aa8510560ab41','0xdef1c0ded9bec7f1a1670819833240f027b25eff'"

TASKS = {
    # A. True totals + first/last activity for every address (whole history)
    "A1 totals: transactions (all years)":
        f"SELECT from_address, to_address, block_timestamp FROM `{DS}.transactions` "
        f"WHERE from_address IN ({SAMPLE}) OR to_address IN ({SAMPLE})",
    "A2 totals: token_transfers (all years)":
        f"SELECT from_address, to_address, block_timestamp FROM `{DS}.token_transfers` "
        f"WHERE from_address IN ({SAMPLE}) OR to_address IN ({SAMPLE})",
    "A3 totals: traces / internal (all years)":
        f"SELECT from_address, to_address, block_timestamp FROM `{DS}.traces` "
        f"WHERE from_address IN ({SAMPLE}) OR to_address IN ({SAMPLE})",
    "A4 totals: transactions (2020-2025 only)":
        f"SELECT from_address, to_address, block_timestamp FROM `{DS}.transactions` "
        f"WHERE DATE(block_timestamp) BETWEEN '{START}' AND '{END}' "
        f"AND (from_address IN ({SAMPLE}) OR to_address IN ({SAMPLE}))",

    # B. Bytecode clones of known Ponzi / honeypot contracts
    "B1 bytecode hashes: contracts (all years)":
        f"SELECT address, TO_HEX(SHA256(bytecode)) h, block_timestamp FROM `{DS}.contracts`",
    "B2 bytecode hashes: contracts (2020-2025)":
        f"SELECT address, TO_HEX(SHA256(bytecode)) h, block_timestamp FROM `{DS}.contracts` "
        f"WHERE DATE(block_timestamp) BETWEEN '{START}' AND '{END}'",

    # C. Rug pulls: Uniswap V2 liquidity burns
    "C1 rug pull: V2 Burn logs (2020-2025)":
        f"SELECT address, topics, data, transaction_hash, block_timestamp FROM `{DS}.logs` "
        f"WHERE DATE(block_timestamp) BETWEEN '{START}' AND '{END}' AND topics[SAFE_OFFSET(0)] = '{UNIV2_BURN}'",

    # D. Flash-loan check for specific attack transactions (one incident day)
    "D1 flash-loan trace check (1 day)":
        f"SELECT transaction_hash, from_address, to_address, input FROM `{DS}.traces` "
        f"WHERE DATE(block_timestamp) = '2023-03-13' AND transaction_hash = '0x00'",

    # E. Benign sampling: 2 random days per month
    "E1 benign sampling: 1 day of transactions":
        f"SELECT from_address, to_address, block_timestamp FROM `{DS}.transactions` "
        f"WHERE DATE(block_timestamp) = '2024-01-15'",

    # G. Fallback MEV detection if Dune is not usable: V2+V3 swap logs
    "G1 MEV fallback: swap logs (2020-2025)":
        f"SELECT address, topics, data, transaction_hash, transaction_index, block_number FROM `{DS}.logs` "
        f"WHERE DATE(block_timestamp) BETWEEN '{START}' AND '{END}' "
        f"AND topics[SAFE_OFFSET(0)] IN ('{UNIV2_SWAP}', '{UNIV3_SWAP}')",
    "G2 MEV fallback: swap logs (1 month)":
        f"SELECT address, topics, data, transaction_hash, transaction_index, block_number FROM `{DS}.logs` "
        f"WHERE DATE(block_timestamp) BETWEEN '2023-01-01' AND '2023-01-31' "
        f"AND topics[SAFE_OFFSET(0)] IN ('{UNIV2_SWAP}', '{UNIV3_SWAP}')",
}

print(f"{'task':45} {'est. scan (GB)':>15}")
for name, sql in TASKS.items():
    try:
        job = client.query(sql, job_config=bigquery.QueryJobConfig(dry_run=True, use_query_cache=False))
        print(f"{name:45} {job.total_bytes_processed / 1024**3:>15,.1f}")
    except Exception as e:
        print(f"{name:45} {'ERROR':>15}  {str(e)[:150]}")

# Table metadata (free): partitioning / clustering decides what filters save money
print()
for t in ["transactions", "logs", "traces", "token_transfers", "contracts"]:
    try:
        tb = client.get_table(f"{DS}.{t}")
        part = tb.time_partitioning.field if tb.time_partitioning else None
        print(f"{t:16} size={tb.num_bytes / 1024**4:6.2f} TB  partition={part}  cluster={tb.clustering_fields}")
    except Exception as e:
        print(f"{t:16} metadata not available: {str(e)[:120]}")

print("\nDone. Send the output back.")
