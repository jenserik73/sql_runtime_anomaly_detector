"""
SQL Runtime Trend Detector
==========================
Finds the top-N sql_ids with the worst (most negative = degrading) trend
in ELAPSED_TIME_DELTA over time, using linear regression in log-space.

A "negative trend" means runtimes are getting WORSE (increasing) over time.
The slope is computed on log10(elapsed) vs. an ordinal time index, making it
robust to the huge dynamic range (µs → hours).

Input: CSV file or Oracle DB connection with columns:
    SNAP_TIME, SQL_ID, ELAPSED_TIME_DELTA (in microseconds)

Usage:
    # From CSV — top 200 degrading sql_ids:
    python sql_trend_detector.py --input data.csv

    # From Oracle DB:
    python sql_trend_detector.py --db --dsn "user/pass@host:1521/SID"

    # Change number of results:
    python sql_trend_detector.py --input data.csv --top 50

    # Export results:
    python sql_trend_detector.py --input data.csv --output trends.csv

    # Require minimum R² fit quality:
    python sql_trend_detector.py --input data.csv --min-r2 0.3
"""

import argparse
import sys
import warnings
import numpy as np
import pandas as pd
from scipy.stats import linregress

warnings.filterwarnings("ignore")

# ─── Oracle SQL ──────────────────────────────────────────────────────────────
ORACLE_QUERY = """
SELECT ss.END_TIME_INTERVAL AS snap_time,
       s.sql_id,
       s.ELAPSED_TIME_DELTA
FROM   hist_sql s,
       HIST_SQL_SNAPSHOT ss
WHERE  s.sql_snap_id = ss.sql_snap_id
ORDER  BY ss.END_TIME_INTERVAL
"""

# ─── Constants ───────────────────────────────────────────────────────────────
MIN_SAMPLES  = 100       # Minimum data points needed to fit a trend line
LOG_EPSILON  = 1e-3     # Avoid log(0)
TOP_N        = 200      # Default number of sql_ids to return
MIN_R2       = 0.0      # Default: no R² filter (include all regardless of fit quality)

MICROSEC_PER = {
    "µs": 1,
    "ms": 1_000,
    "s":  1_000_000,
    "m":  60_000_000,
    "h":  3_600_000_000,
}


# ─── Helpers ─────────────────────────────────────────────────────────────────

def human_readable(microseconds: float) -> str:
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
    df["SNAP_TIME"] = pd.to_datetime(df["SNAP_TIME"], errors="coerce")
    df.dropna(subset=["ELAPSED_TIME_DELTA", "SQL_ID", "SNAP_TIME"], inplace=True)
    df = df[df["ELAPSED_TIME_DELTA"] > 0]
    df.sort_values("SNAP_TIME", inplace=True)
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
    df["SNAP_TIME"] = pd.to_datetime(df["SNAP_TIME"], errors="coerce")
    df = df[df["ELAPSED_TIME_DELTA"] > 0]
    df.sort_values("SNAP_TIME", inplace=True)
    return df


# ─── Trend calculation ────────────────────────────────────────────────────────

def compute_trend(group: pd.DataFrame) -> dict | None:
    """
    Fit a linear regression on log10(elapsed) vs. time (seconds from first snap).
    Returns a dict of trend metrics, or None if not enough data.

    Slope interpretation (log10 units per day):
        +0.1  →  runtime increases ~26% per day  (10^0.1 ≈ 1.26)
        +0.3  →  runtime doubles every ~1 day    (10^0.3 ≈ 2.0)
        -0.1  →  runtime decreasing (improving)
    """
    if len(group) < MIN_SAMPLES:
        return None

    # Use median elapsed per snapshot to reduce within-snapshot noise
    snap_med = (
        group.groupby("SNAP_TIME")["ELAPSED_TIME_DELTA"]
        .median()
        .reset_index()
        .sort_values("SNAP_TIME")
    )

    if len(snap_med) < MIN_SAMPLES:
        return None

    t0      = snap_med["SNAP_TIME"].iloc[0]
    # Time axis in days for interpretable slope units
    t_days  = (snap_med["SNAP_TIME"] - t0).dt.total_seconds() / 86_400
    log_y   = np.log10(np.maximum(snap_med["ELAPSED_TIME_DELTA"].values, LOG_EPSILON))

    if t_days.max() == 0:
        return None  # all snapshots at same time — can't compute trend

    slope, intercept, r_value, p_value, std_err = linregress(t_days, log_y)

    r2         = r_value ** 2
    n_snaps    = len(snap_med)
    n_total    = len(group)
    first_snap = snap_med["SNAP_TIME"].iloc[0]
    last_snap  = snap_med["SNAP_TIME"].iloc[-1]
    span_days  = t_days.max()

    # Predicted start/end from regression line
    elapsed_start = 10 ** intercept                              # at t=0
    elapsed_end   = 10 ** (intercept + slope * span_days)       # at t=max

    # Total degradation factor (end / start from the trend line)
    degradation_factor = elapsed_end / elapsed_start if elapsed_start > 0 else float("inf")

    # Per-snap percentiles for context
    all_vals = group["ELAPSED_TIME_DELTA"].values
    p50 = np.percentile(all_vals, 50)
    p99 = np.percentile(all_vals, 99)

    return {
        "slope_log10_per_day": slope,          # KEY metric — higher = worse degradation
        "r2":                  r2,
        "p_value":             p_value,
        "degradation_factor":  degradation_factor,
        "elapsed_start_us":    elapsed_start,
        "elapsed_end_us":      elapsed_end,
        "span_days":           span_days,
        "n_snapshots":         n_snaps,
        "n_executions":        n_total,
        "first_snap":          first_snap,
        "last_snap":           last_snap,
        "p50_us":              p50,
        "p99_us":              p99,
    }


# ─── Main analysis ────────────────────────────────────────────────────────────

def analyze_trends(df: pd.DataFrame, top_n: int, min_r2: float) -> pd.DataFrame:
    grouped = df.groupby("SQL_ID")
    total   = len(grouped)

    print(f"\n{'─'*65}")
    print(f"  Computing trends for {len(df):,} rows across {total:,} unique sql_ids")
    print(f"  Top N: {top_n}  |  Min R²: {min_r2}  |  Min samples: {MIN_SAMPLES}")
    print(f"{'─'*65}\n")

    rows = []
    skipped = 0

    for sql_id, group in grouped:
        result = compute_trend(group)
        if result is None:
            skipped += 1
            continue
        if result["r2"] < min_r2:
            skipped += 1
            continue
        result["sql_id"] = sql_id
        rows.append(result)

    if not rows:
        print("  ✓ No trends computed — try lowering --min-samples or --min-r2\n")
        return pd.DataFrame()

    trends = pd.DataFrame(rows)

    # Sort by slope descending = worst degraders first
    trends.sort_values("slope_log10_per_day", ascending=False, inplace=True)
    trends.reset_index(drop=True, inplace=True)

    print(f"  Computed trends for {len(trends):,} sql_ids  ({skipped:,} skipped — too few samples or low R²)")

    # Return only the top N degrading (positive slope = getting slower)
    degrading = trends[trends["slope_log10_per_day"] > 0].head(top_n)

    if degrading.empty:
        print("  ✓ No sql_ids show a degrading runtime trend.\n")
        return pd.DataFrame()

    return degrading


# ─── Report ───────────────────────────────────────────────────────────────────

def print_report(trends: pd.DataFrame, top_n: int) -> None:
    if trends.empty:
        return

    print(f"\n{'═'*75}")
    print(f"  TOP {len(trends)} SQL_IDs WITH WORST RUNTIME DEGRADATION TREND")
    print(f"{'═'*75}")
    print(f"  {'#':<5} {'SQL_ID':<15} {'SLOPE':>10} {'R²':>6} {'DEGRAD':>9} "
          f"{'START':>12} {'END':>12} {'SPAN':>8} {'SNAPS':>6}")
    print(f"  {'─'*5} {'─'*15} {'─'*10} {'─'*6} {'─'*9} "
          f"{'─'*12} {'─'*12} {'─'*8} {'─'*6}")

    for rank, (_, row) in enumerate(trends.iterrows(), 1):
        slope   = row["slope_log10_per_day"]
        r2      = row["r2"]
        factor  = row["degradation_factor"]
        start   = human_readable(row["elapsed_start_us"])
        end     = human_readable(row["elapsed_end_us"])
        span    = f"{row['span_days']:.1f}d"
        snaps   = int(row["n_snapshots"])
        sql_id  = str(row["sql_id"])

        # Degrad: "×N.N" means N times slower over the observed period
        factor_str = f"×{factor:.1f}" if factor < 10_000 else f"×{factor:,.0f}"

        print(f"  {rank:<5} {sql_id:<15} {slope:>+10.4f} {r2:>6.3f} {factor_str:>9} "
              f"{start:>12} {end:>12} {span:>8} {snaps:>6}")

    print(f"\n  Columns:")
    print(f"    SLOPE   = log10(µs) per day — higher = faster degradation")
    print(f"    R²      = fit quality (1.0 = perfect linear trend)")
    print(f"    DEGRAD  = how many times slower at end vs start (trend line)")
    print(f"    START   = predicted runtime at first snapshot")
    print(f"    END     = predicted runtime at last snapshot")
    print(f"    SPAN    = days between first and last snapshot")
    print(f"    SNAPS   = number of distinct snapshots\n")

    # Highlight the worst offenders
    worst = trends.head(5)
    print(f"  {'─'*65}")
    print(f"  TOP 5 WORST DEGRADERS:")
    for _, row in worst.iterrows():
        sql_id = row["sql_id"]
        factor = row["degradation_factor"]
        span   = row["span_days"]
        slope  = row["slope_log10_per_day"]
        start  = human_readable(row["elapsed_start_us"])
        end    = human_readable(row["elapsed_end_us"])
        print(f"\n  ▶ {sql_id}")
        print(f"    {start} → {end}  over {span:.1f} days  "
              f"(×{factor:.1f} slower, slope={slope:+.4f})")
        print(f"    Period: {row['first_snap'].date()} → {row['last_snap'].date()}  "
              f"|  P50: {human_readable(row['p50_us'])}  "
              f"|  P99: {human_readable(row['p99_us'])}  "
              f"|  R²={row['r2']:.3f}")
    print()


# ─── CLI ─────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Find SQL statements with the worst degrading runtime trend."
    )
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--input",  metavar="FILE.csv",
                        help="CSV file exported from the SQL query")
    source.add_argument("--db",     action="store_true",
                        help="Connect directly to Oracle DB")

    p.add_argument("--dsn",         metavar="user/pass@host:port/SID",
                   help="Oracle DSN (required with --db)")
    p.add_argument("--top",         type=int, default=TOP_N,
                   help=f"Number of sql_ids to return (default: {TOP_N})")
    p.add_argument("--min-r2",      type=float, default=MIN_R2,
                   help="Minimum R² to include a sql_id (0–1, default: 0.0 = no filter)")
    p.add_argument("--min-samples", type=int, default=MIN_SAMPLES,
                   help=f"Min snapshot points needed per sql_id (default: {MIN_SAMPLES})")
    p.add_argument("--output",      metavar="FILE.csv",
                   help="Save trend results to CSV")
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
    print(f"[INFO] Time range: {df['SNAP_TIME'].min()} → {df['SNAP_TIME'].max()}")
    print(f"[INFO] Runtime range: {human_readable(df['ELAPSED_TIME_DELTA'].min())} "
          f"→ {human_readable(df['ELAPSED_TIME_DELTA'].max())}")

    # ── Analyze ──
    trends = analyze_trends(df, args.top, args.min_r2)

    # ── Report ──
    print_report(trends, args.top)

    # ── Export ──
    if args.output and not trends.empty:
        export = trends.copy()
        export["first_snap"] = export["first_snap"].astype(str)
        export["last_snap"]  = export["last_snap"].astype(str)
        export.to_csv(args.output, index=False)
        print(f"[INFO] Results saved to: {args.output}")


if __name__ == "__main__":
    main()
