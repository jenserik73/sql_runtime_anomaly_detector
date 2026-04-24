"""
SQL Runtime Anomaly Detector
============================
Detects anomalous ELAPSED_TIME_DELTA values per sql_id using log-space
statistics (Z-score, MAD, and percentile bounds).

Input: CSV file or Oracle DB connection with columns:
    SNAP_TIME, SQL_ID, ELAPSED_TIME_DELTA (in microseconds)

Usage:
    # From CSV:
    python sql_anomaly_detector.py --input data.csv

    # From Oracle DB:
    python sql_anomaly_detector.py --db --dsn "user/pass@host:1521/SID"

    # Tune sensitivity:
    python sql_anomaly_detector.py --input data.csv --method mad --threshold 3.5

    # Export anomalies:
    python sql_anomaly_detector.py --input data.csv --output anomalies.csv
"""

import argparse
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.stats import median_abs_deviation

warnings.filterwarnings("ignore")

# ─── SQL query to run against Oracle ────────────────────────────────────────
ORACLE_QUERY = """
SELECT ss.END_TIME_INTERVAL AS snap_time,
       s.sql_id,
       s.ELAPSED_TIME_DELTA
FROM   hist_sql s,
       HIST_SQL_SNAPSHOT ss
WHERE  s.sql_snap_id = ss.sql_snap_id
"""

# ─── Constants ───────────────────────────────────────────────────────────────
MIN_SAMPLES   = 30          # Minimum runs needed before flagging anomalies
LOG_EPSILON   = 1e-3        # Avoids log(0); runtimes below this (µs) are suspect anyway
MICROSEC_PER  = {           # For human-readable output
    "µs": 1,
    "ms": 1_000,
    "s":  1_000_000,
    "m":  60_000_000,
    "h":  3_600_000_000,
}


# ─── Helpers ─────────────────────────────────────────────────────────────────

def human_readable(microseconds: float) -> str:
    """Convert microseconds to the most appropriate unit."""
    for unit, factor in reversed(list(MICROSEC_PER.items())):
        if abs(microseconds) >= factor:
            return f"{microseconds / factor:.2f} {unit}"
    return f"{microseconds:.2f} µs"


def load_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df.columns = [c.upper().strip() for c in df.columns]
    required = {"SNAP_TIME", "SQL_ID", "ELAPSED_TIME_DELTA"}
    missing = required - set(df.columns)
    if missing:
        sys.exit(f"[ERROR] Missing columns in CSV: {missing}")
    df["ELAPSED_TIME_DELTA"] = pd.to_numeric(df["ELAPSED_TIME_DELTA"], errors="coerce")
    df.dropna(subset=["ELAPSED_TIME_DELTA", "SQL_ID"], inplace=True)
    df = df[df["ELAPSED_TIME_DELTA"] > 0]
    return df


def load_oracle(dsn: str) -> pd.DataFrame:
    try:
        import oracledb
    except ImportError:
        sys.exit("[ERROR] 'oracledb' package not installed. Run: pip install oracledb")
    user, rest = dsn.split("/", 1)
    password, connect_string = rest.split("@", 1)
    conn = oracledb.connect(user=user, password=password, dsn=connect_string)
    df = pd.read_sql(ORACLE_QUERY, conn)
    df.columns = [c.upper() for c in df.columns]
    df = df[df["ELAPSED_TIME_DELTA"] > 0]
    return df


# ─── Detection methods ────────────────────────────────────────────────────────

def detect_zscore(log_vals: np.ndarray, threshold: float) -> np.ndarray:
    """Standard Z-score in log-space."""
    mean = np.mean(log_vals)
    std  = np.std(log_vals, ddof=1)
    if std == 0:
        return np.zeros(len(log_vals), dtype=bool)
    z = (log_vals - mean) / std
    return np.abs(z) > threshold, z


def detect_mad(log_vals: np.ndarray, threshold: float) -> np.ndarray:
    """Median Absolute Deviation — robust to existing outliers."""
    med = np.median(log_vals)
    mad = median_abs_deviation(log_vals, scale="normal")  # scale=1.4826
    if mad == 0:
        return np.zeros(len(log_vals), dtype=bool), np.zeros(len(log_vals))
    score = np.abs(log_vals - med) / mad
    return score > threshold, score


def detect_percentile(log_vals: np.ndarray, low: float = 1.0, high: float = 99.0) -> tuple:
    """Flag values outside [low, high] percentiles."""
    p_low  = np.percentile(log_vals, low)
    p_high = np.percentile(log_vals, high)
    flags  = (log_vals < p_low) | (log_vals > p_high)
    # Score: distance beyond the fence (0 = inside)
    score = np.where(
        log_vals < p_low,  p_low  - log_vals,
        np.where(log_vals > p_high, log_vals - p_high, 0.0)
    )
    return flags, score


# ─── Main detection loop ──────────────────────────────────────────────────────

def analyze(df: pd.DataFrame, method: str, threshold: float,
            pct_low: float, pct_high: float) -> pd.DataFrame:

    results = []

    grouped = df.groupby("SQL_ID")
    total   = len(grouped)

    print(f"\n{'─'*60}")
    print(f"  Analyzing {len(df):,} rows across {total:,} unique sql_ids")
    print(f"  Method: {method.upper()}  |  Threshold: {threshold}")
    print(f"{'─'*60}\n")

    for sql_id, group in grouped:
        vals     = group["ELAPSED_TIME_DELTA"].values.astype(float)
        n        = len(vals)
        log_vals = np.log10(np.maximum(vals, LOG_EPSILON))

        # Skip if not enough data
        if n < MIN_SAMPLES:
            continue

        # Choose detection method
        if method == "zscore":
            flags, scores = detect_zscore(log_vals, threshold)
        elif method == "mad":
            flags, scores = detect_mad(log_vals, threshold)
        elif method == "percentile":
            flags, scores = detect_percentile(log_vals, pct_low, pct_high)
        else:
            sys.exit(f"[ERROR] Unknown method: {method}")

        if not np.any(flags):
            continue

        # Build stats for context
        p50  = np.percentile(vals, 50)
        p99  = np.percentile(vals, 99)
        p1   = np.percentile(vals, 1)
        mean = np.mean(vals)

        anomaly_rows = group.iloc[flags].copy()
        anomaly_rows["anomaly_score"]    = scores[flags]
        anomaly_rows["p50_us"]           = p50
        anomaly_rows["p99_us"]           = p99
        anomaly_rows["p1_us"]            = p1
        anomaly_rows["mean_us"]          = mean
        anomaly_rows["sample_size"]      = n
        anomaly_rows["direction"]        = np.where(
            vals[flags] > mean, "TOO SLOW", "TOO FAST"
        )
        results.append(anomaly_rows)

    if not results:
        print("  ✓ No anomalies detected.\n")
        return pd.DataFrame()

    out = pd.concat(results, ignore_index=True)
    out.sort_values(["SQL_ID", "anomaly_score"], ascending=[True, False], inplace=True)
    return out


# ─── Report ───────────────────────────────────────────────────────────────────

def print_report(anomalies: pd.DataFrame) -> None:
    if anomalies.empty:
        return

    print(f"{'═'*70}")
    print(f"  ANOMALY REPORT  —  {len(anomalies):,} anomalous executions found")
    print(f"{'═'*70}\n")

    for sql_id, grp in anomalies.groupby("SQL_ID"):
        n_anomalies = len(grp)
        sample_size = grp["sample_size"].iloc[0]
        p50         = grp["p50_us"].iloc[0]
        p99         = grp["p99_us"].iloc[0]
        p1          = grp["p1_us"].iloc[0]

        print(f"  SQL_ID: {sql_id}  ({n_anomalies} anomaly / {sample_size:,} total runs)")
        print(f"  Baseline  →  P1: {human_readable(p1)}  |  P50: {human_readable(p50)}  |  P99: {human_readable(p99)}")
        print(f"  {'SNAP_TIME':<26} {'ELAPSED':>12} {'vs P50':>10} {'SCORE':>8} {'DIR':>10}")
        print(f"  {'─'*26} {'─'*12} {'─'*10} {'─'*8} {'─'*10}")

        for _, row in grp.head(20).iterrows():          # cap output at 20 per sql_id
            elapsed   = row["ELAPSED_TIME_DELTA"]
            ratio     = elapsed / p50 if p50 > 0 else float("inf")
            ratio_str = f"{ratio:,.1f}×"
            direction = row["direction"]
            score     = row["anomaly_score"]
            snap      = str(row.get("SNAP_TIME", ""))[:26]

            print(f"  {snap:<26} {human_readable(elapsed):>12} {ratio_str:>10} {score:>8.2f} {direction:>10}")

        if len(grp) > 20:
            print(f"  ... and {len(grp) - 20} more (use --output to export all)")
        print()


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Detect anomalous SQL runtimes from Oracle AWR history."
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--input",  metavar="FILE.csv",
                        help="CSV file exported from the SQL query")
    source.add_argument("--db",     action="store_true",
                        help="Connect directly to Oracle DB")

    p.add_argument("--dsn",       metavar="user/pass@host:port/SID",
                   help="Oracle DSN (required with --db)")
    p.add_argument("--method",    choices=["zscore", "mad", "percentile"],
                   default="mad",
                   help="Detection algorithm (default: mad)")
    p.add_argument("--threshold", type=float, default=3.5,
                   help="Anomaly threshold (default: 3.5)")
    p.add_argument("--pct-low",   type=float, default=1.0,
                   help="Lower percentile bound for 'percentile' method (default: 1.0)")
    p.add_argument("--pct-high",  type=float, default=99.0,
                   help="Upper percentile bound for 'percentile' method (default: 99.0)")
    p.add_argument("--min-samples", type=int, default=MIN_SAMPLES,
                   help=f"Min executions before flagging a sql_id (default: {MIN_SAMPLES})")
    p.add_argument("--output",    metavar="FILE.csv",
                   help="Save anomalies to CSV")
    return p.parse_args()


def main():
    args = parse_args()
    global MIN_SAMPLES
    MIN_SAMPLES = args.min_samples

    # ── Load data ──
    if args.input:
        print(f"[INFO] Loading data from: {args.input}")
        df = load_csv(args.input)
    else:
        if not args.dsn:
            sys.exit("[ERROR] --dsn is required when using --db")
        print(f"[INFO] Connecting to Oracle: {args.dsn.split('@')[-1]}")
        df = load_oracle(args.dsn)

    print(f"[INFO] Loaded {len(df):,} rows, {df['SQL_ID'].nunique():,} unique sql_ids")
    print(f"[INFO] Runtime range: {human_readable(df['ELAPSED_TIME_DELTA'].min())} "
          f"→ {human_readable(df['ELAPSED_TIME_DELTA'].max())}")

    # ── Detect ──
    anomalies = analyze(df, args.method, args.threshold, args.pct_low, args.pct_high)

    # ── Report ──
    print_report(anomalies)

    # ── Export ──
    if args.output and not anomalies.empty:
        anomalies.to_csv(args.output, index=False)
        print(f"[INFO] Anomalies saved to: {args.output}")


if __name__ == "__main__":
    main()
