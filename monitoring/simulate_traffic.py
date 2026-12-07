"""Send applications to the running API to generate production logs.

    python -m monitoring.simulate_traffic --n 150            # normal traffic
    python -m monitoring.simulate_traffic --n 150 --drift 1  # riskier population
then:
    python -m monitoring.drift_report --scenario logs
"""
from __future__ import annotations

import argparse

import requests

from monitoring.drift_report import simulate_drift
from src.data import FEATURES, load_splits


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--n", type=int, default=150)
    p.add_argument("--drift", type=float, default=0.0, help="drift intensity in [0, 1]")
    args = p.parse_args()

    *_, test_readable = load_splits()
    df = test_readable[FEATURES].sample(args.n, replace=True, random_state=1)
    if args.drift > 0:
        df = simulate_drift(df, args.drift)
    df["duration"] = df["duration"].round().astype(int)

    high = 0
    for rec in df.to_dict(orient="records"):
        r = requests.post(f"{args.url}/predict", json=rec, timeout=10)
        r.raise_for_status()
        high += r.json()["decision"] == "high_risk"
    print(f"sent {len(df)} requests, {high} flagged high_risk")


if __name__ == "__main__":
    main()
