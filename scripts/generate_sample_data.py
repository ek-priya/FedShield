"""
FedShield - scripts/generate_sample_data.py

Generates a SYNTHETIC network-traffic dataset for testing FedShield before the
real CICIDS2017 files are downloaded.

IMPORTANT - READ THIS
---------------------
This data is produced by random-number rules written for this project. It is
NOT real network traffic, NOT real cyberattacks and NOT a CICIDS2017 copy.
The "ATTACK" patterns are only rough, made-up shapes (flood-like, scan-like,
brute-force-like). Results obtained on this data say nothing about real-world
detection performance and must not be reported as such.

Usage (from the FedShield folder):
    python scripts\\generate_sample_data.py
    python scripts\\generate_sample_data.py --rows 10000 --attack-percent 25 --seed 7
    python scripts\\generate_sample_data.py --output data\\sample\\my_synthetic_traffic.csv
"""

import argparse
import sys
from pathlib import Path

# Make "config" and "backend" importable when running "python scripts\xxx.py".
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from backend.dataset_manager import (  # noqa: E402
    format_dataset_summary,
    get_dataset_summary,
    load_dataset,
)
from config.constants import LABEL_COLUMN  # noqa: E402
from config.settings import RANDOM_SEED, SYNTHETIC_DATASET_PATH, SYNTHETIC_ROWS  # noqa: E402

# ---------------------------------------------------------------------------
# Settings of the generator
# ---------------------------------------------------------------------------
SYNTHETIC_LABEL_BENIGN = "BENIGN"
SYNTHETIC_LABEL_ATTACK = "ATTACK"

DEFAULT_ATTACK_PERCENT = 30.0
MIN_ROWS = 100
MIN_ROWS_PER_CLASS = 10

# A small share of ATTACK rows is generated with the BENIGN rules ("stealthy"
# attacks). This makes the classes overlap, so the task is not trivially perfect.
OVERLAP_FRACTION = 0.05

# How the (non-stealthy) attack rows are split between the three made-up patterns.
ATTACK_PATTERN_PROBS = [0.40, 0.30, 0.30]  # flood-like, scan-like, brute-force-like

MIN_DURATION_US = 100.0           # flow duration limits in microseconds
MAX_DURATION_US = 120_000_000.0   # 120 seconds

BENIGN_PORTS = np.array([80, 443, 53, 22, 8080, 3389, 445, 123, 25, 993])
BENIGN_PORT_PROBS = np.array([0.28, 0.35, 0.12, 0.04, 0.04, 0.03, 0.04, 0.04, 0.03, 0.03])
BENIGN_PORT_PROBS = BENIGN_PORT_PROBS / BENIGN_PORT_PROBS.sum()

# Column names follow the CICIDS2017 style so the same pipeline handles both.
FEATURE_COLUMNS = [
    "Destination Port",
    "Protocol",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Mean",
    "Bwd Packet Length Mean",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Packet Length Mean",
    "Packet Length Std",
    "SYN Flag Count",
    "ACK Flag Count",
    "FIN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
]


# ---------------------------------------------------------------------------
# Building a flow table from basic random quantities
# ---------------------------------------------------------------------------
def _build_flow_frame(
    duration_us, fwd_pkts, bwd_pkts, fwd_len_mean, bwd_len_mean, std_factor,
    syn, ack, fin, rst, psh, dest_port, protocol,
) -> pd.DataFrame:
    """Compute all columns from the basic random quantities (keeps columns consistent)."""
    duration_us = np.clip(duration_us, MIN_DURATION_US, MAX_DURATION_US)
    fwd_pkts = np.maximum(fwd_pkts, 1).astype(np.int64)
    bwd_pkts = np.maximum(bwd_pkts, 0).astype(np.int64)
    total_pkts = fwd_pkts + bwd_pkts

    fwd_total_len = np.round(fwd_pkts * np.maximum(fwd_len_mean, 0.0)).astype(np.int64)
    bwd_total_len = np.round(bwd_pkts * np.maximum(bwd_len_mean, 0.0)).astype(np.int64)
    total_len = fwd_total_len + bwd_total_len

    seconds = duration_us / 1_000_000.0
    packet_len_mean = total_len / total_pkts
    packet_len_std = np.where(total_pkts > 1, packet_len_mean * std_factor, 0.0)

    def flag(counts):
        """A flag count cannot be negative or larger than the packet count."""
        return np.minimum(np.maximum(counts, 0), total_pkts).astype(np.int64)

    return pd.DataFrame({
        "Destination Port": np.asarray(dest_port, dtype=np.int64),
        "Protocol": np.asarray(protocol, dtype=np.int64),
        "Flow Duration": duration_us,
        "Total Fwd Packets": fwd_pkts,
        "Total Backward Packets": bwd_pkts,
        "Total Length of Fwd Packets": fwd_total_len,
        "Total Length of Bwd Packets": bwd_total_len,
        "Fwd Packet Length Mean": fwd_total_len / fwd_pkts,
        "Bwd Packet Length Mean": np.where(bwd_pkts > 0, bwd_total_len / np.maximum(bwd_pkts, 1), 0.0),
        "Flow Bytes/s": total_len / seconds,
        "Flow Packets/s": total_pkts / seconds,
        "Flow IAT Mean": duration_us / np.maximum(total_pkts - 1, 1),
        "Packet Length Mean": packet_len_mean,
        "Packet Length Std": packet_len_std,
        "SYN Flag Count": flag(syn),
        "ACK Flag Count": flag(ack),
        "FIN Flag Count": flag(fin),
        "RST Flag Count": flag(rst),
        "PSH Flag Count": flag(psh),
    })[FEATURE_COLUMNS]


# ---------------------------------------------------------------------------
# Traffic patterns (all made up for testing)
# ---------------------------------------------------------------------------
def _benign_flows(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Normal-looking flows: moderate size, mixed ports, mostly TCP, many ACKs."""
    duration = rng.lognormal(11.0, 2.0, n)
    fwd = 1 + rng.poisson(5, n)
    bwd = rng.poisson(fwd * rng.uniform(0.5, 1.3, n))
    total = fwd + bwd

    ports = rng.choice(BENIGN_PORTS, size=n, p=BENIGN_PORT_PROBS)
    random_high = rng.random(n) < 0.10
    ports = np.where(random_high, rng.integers(1024, 65536, n), ports)

    protocol = rng.choice([6, 17, 1], size=n, p=[0.75, 0.22, 0.03])
    protocol = np.where(np.isin(ports, [53, 123]), 17, protocol)  # DNS / NTP use UDP
    ports = np.where(protocol == 1, 0, ports)                     # ICMP has no port

    return _build_flow_frame(
        duration_us=duration, fwd_pkts=fwd, bwd_pkts=bwd,
        fwd_len_mean=rng.lognormal(4.8, 0.8, n),
        bwd_len_mean=rng.lognormal(5.6, 1.0, n),
        std_factor=rng.uniform(0.3, 1.5, n),
        syn=rng.binomial(1, 0.35, n),
        ack=rng.binomial(total, 0.85),
        fin=rng.binomial(1, 0.30, n),
        rst=rng.binomial(1, 0.03, n),
        psh=rng.binomial(total, 0.25),
        dest_port=ports, protocol=protocol,
    )


def _flood_like_flows(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Made-up 'flood-like' pattern: very short, many small forward packets, many SYNs."""
    fwd = 10 + rng.poisson(40, n)
    bwd = rng.poisson(1.0, n)
    total = fwd + bwd
    return _build_flow_frame(
        duration_us=rng.lognormal(8.5, 1.2, n), fwd_pkts=fwd, bwd_pkts=bwd,
        fwd_len_mean=rng.lognormal(4.0, 0.4, n),
        bwd_len_mean=rng.lognormal(4.0, 0.5, n),
        std_factor=rng.uniform(0.05, 0.4, n),
        syn=rng.binomial(fwd, 0.7),
        ack=rng.binomial(total, 0.10),
        fin=np.zeros(n, dtype=np.int64),
        rst=rng.binomial(1, 0.30, n),
        psh=rng.binomial(1, 0.05, n),
        dest_port=rng.choice([80, 443, 8080], size=n),
        protocol=rng.choice([6, 17], size=n, p=[0.85, 0.15]),
    )


def _scan_like_flows(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Made-up 'scan-like' pattern: tiny flows to random ports, one SYN, few ACKs."""
    fwd = rng.integers(1, 4, n)
    bwd = rng.integers(0, 2, n)
    total = fwd + bwd
    return _build_flow_frame(
        duration_us=rng.lognormal(7.5, 1.0, n), fwd_pkts=fwd, bwd_pkts=bwd,
        fwd_len_mean=rng.uniform(0, 60, n),
        bwd_len_mean=rng.uniform(0, 40, n),
        std_factor=rng.uniform(0.0, 0.3, n),
        syn=np.ones(n, dtype=np.int64),
        ack=rng.binomial(total, 0.10),
        fin=np.zeros(n, dtype=np.int64),
        rst=rng.binomial(1, 0.60, n),
        psh=np.zeros(n, dtype=np.int64),
        dest_port=rng.integers(1, 65536, n),
        protocol=np.full(n, 6, dtype=np.int64),
    )


def _brute_force_like_flows(rng: np.random.Generator, n: int) -> pd.DataFrame:
    """Made-up 'brute-force-like' pattern: login-service ports, medium flows, many ACK/PSH."""
    fwd = 8 + rng.poisson(12, n)
    bwd = rng.poisson(fwd * 0.9)
    total = fwd + bwd
    return _build_flow_frame(
        duration_us=rng.lognormal(13.0, 1.0, n), fwd_pkts=fwd, bwd_pkts=bwd,
        fwd_len_mean=rng.lognormal(4.2, 0.3, n),
        bwd_len_mean=rng.lognormal(4.4, 0.3, n),
        std_factor=rng.uniform(0.2, 0.7, n),
        syn=rng.binomial(1, 0.5, n),
        ack=rng.binomial(total, 0.90),
        fin=rng.binomial(1, 0.5, n),
        rst=rng.binomial(1, 0.10, n),
        psh=rng.binomial(total, 0.40),
        dest_port=rng.choice([22, 21, 23, 3389, 445], size=n),
        protocol=np.full(n, 6, dtype=np.int64),
    )


ATTACK_PATTERN_GENERATORS = [_flood_like_flows, _scan_like_flows, _brute_force_like_flows]


# ---------------------------------------------------------------------------
# Public functions
# ---------------------------------------------------------------------------
def resolve_attack_percent(benign_percent: float = None, attack_percent: float = None) -> float:
    """Work out the attack percentage from the two optional percentage options."""
    if benign_percent is None and attack_percent is None:
        return DEFAULT_ATTACK_PERCENT
    if attack_percent is None:
        return 100.0 - benign_percent
    if benign_percent is not None and abs(benign_percent + attack_percent - 100.0) > 0.01:
        raise ValueError(
            f"--benign-percent ({benign_percent}) and --attack-percent ({attack_percent}) must add up to 100."
        )
    return attack_percent


def generate_synthetic_dataset(
    num_rows: int = SYNTHETIC_ROWS,
    attack_percent: float = DEFAULT_ATTACK_PERCENT,
    random_seed: int = RANDOM_SEED,
) -> pd.DataFrame:
    """Create the synthetic DataFrame (features + 'Label' column of BENIGN / ATTACK).

    The same arguments always give the same data (fixed random seed).
    """
    if num_rows < MIN_ROWS:
        raise ValueError(f"--rows must be at least {MIN_ROWS}.")
    if not 0.0 < attack_percent < 100.0:
        raise ValueError("The attack percentage must be between 0 and 100 (exclusive).")

    n_attack = int(round(num_rows * attack_percent / 100.0))
    n_benign = num_rows - n_attack
    if min(n_attack, n_benign) < MIN_ROWS_PER_CLASS:
        raise ValueError(
            f"Each class needs at least {MIN_ROWS_PER_CLASS} rows; got {n_benign} benign and {n_attack} attack. "
            "Increase --rows or adjust the percentages."
        )

    rng = np.random.default_rng(random_seed)

    n_overlap = int(round(n_attack * OVERLAP_FRACTION))
    pattern_counts = rng.multinomial(n_attack - n_overlap, ATTACK_PATTERN_PROBS)

    parts = []
    benign = _benign_flows(rng, n_benign)
    benign[LABEL_COLUMN] = SYNTHETIC_LABEL_BENIGN
    parts.append(benign)

    for generator, count in zip(ATTACK_PATTERN_GENERATORS, pattern_counts):
        frame = generator(rng, int(count))
        frame[LABEL_COLUMN] = SYNTHETIC_LABEL_ATTACK
        parts.append(frame)

    stealthy = _benign_flows(rng, n_overlap)       # attacks that look like normal traffic
    stealthy[LABEL_COLUMN] = SYNTHETIC_LABEL_ATTACK
    parts.append(stealthy)

    data = pd.concat(parts, ignore_index=True)
    data = data.iloc[rng.permutation(len(data))].reset_index(drop=True)

    float_columns = data.select_dtypes(include=["float64"]).columns
    data[float_columns] = data[float_columns].round(4)

    values = data[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    if not np.isfinite(values).all():  # safety check: should never happen
        raise RuntimeError("The generator produced NaN or infinite values.")
    return data


def save_synthetic_dataset(df: pd.DataFrame, output_path) -> Path:
    """Save the synthetic dataset as CSV and return the path."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def main(argv=None) -> int:
    """Command line entry point. Returns 0 on success, 1 on error."""
    parser = argparse.ArgumentParser(
        description="Generate a SYNTHETIC network traffic dataset for FedShield testing."
    )
    parser.add_argument("--rows", type=int, default=SYNTHETIC_ROWS,
                        help=f"number of records (default {SYNTHETIC_ROWS})")
    parser.add_argument("--benign-percent", type=float, default=None, help="percentage of BENIGN records")
    parser.add_argument("--attack-percent", type=float, default=None,
                        help=f"percentage of ATTACK records (default {DEFAULT_ATTACK_PERCENT})")
    parser.add_argument("--seed", type=int, default=RANDOM_SEED, help=f"random seed (default {RANDOM_SEED})")
    parser.add_argument("--output", default=str(SYNTHETIC_DATASET_PATH), help="output CSV path")
    args = parser.parse_args(argv)

    try:
        attack_percent = resolve_attack_percent(args.benign_percent, args.attack_percent)
        df = generate_synthetic_dataset(args.rows, attack_percent, args.seed)
        path = save_synthetic_dataset(df, args.output)

        print("=" * 70)
        print("SYNTHETIC DATA - made from random rules, NOT real network measurements")
        print("and NOT real cyberattacks. Use it only to test the FedShield software.")
        print("=" * 70)
        print(f"Saved to: {path}")
        print(f"Seed: {args.seed}\n")

        # Reload through the dataset manager to prove the file is compatible.
        reloaded = load_dataset(path)
        print(format_dataset_summary(get_dataset_summary(reloaded), "Summary of the saved file"))
        print("\nNext step:")
        print(f"  python -m backend.dataset_manager build --input \"{path}\"")
        return 0
    except (ValueError, OSError, RuntimeError) as exc:
        print(f"ERROR: {exc}")
        return 1


if __name__ == "__main__":
    sys.exit(main())