"""Summarise a JMeter .jtl (CSV) result: latency of answered (200) requests vs shed (503).

    python tests/load/summarize_jtl.py tests/load/results/jmeter.jtl
"""
import csv
import json
import math
import sys
from collections import Counter


def p95(values):
    return sorted(values)[max(0, math.ceil(0.95 * len(values)) - 1)] if values else 0


def summarise(path):
    codes, lat, by_label = Counter(), [], Counter()
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if row["label"] != "POST /query":
                continue
            codes[row["responseCode"]] += 1
            by_label[row["threadName"].split(" ")[0]] += 1
            if row["responseCode"] == "200":
                lat.append(int(row["elapsed"]))
    total = sum(codes.values())
    real_errors = total - codes["200"] - codes["503"]
    return {
        "requests": total, "response_codes": dict(codes), "by_thread_group": dict(by_label),
        "answered_p95_ms": p95(lat), "answered_mean_ms": round(sum(lat) / len(lat), 1) if lat else 0,
        "real_error_rate_pct": round(100 * real_errors / total, 2) if total else 0,
        "shed_pct": round(100 * codes["503"] / total, 2) if total else 0,
    }


if __name__ == "__main__":
    print(json.dumps(summarise(sys.argv[1]), indent=2))
