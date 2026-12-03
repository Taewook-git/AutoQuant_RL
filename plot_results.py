"""Plot accuracy vs latency trade-offs from the training log."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt

from utils.logger import get_logger


def _read_results_csv(path: Path) -> List[Tuple[float, float, float]]:
    points: List[Tuple[float, float, float]] = []
    with path.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                update = float(row.get("update", "nan"))
                accuracy = float(row.get("accuracy", "nan"))
                latency = float(row.get("latency_ms", "nan"))
            except ValueError:
                continue
            if any(map(lambda v: v != v, (update, accuracy, latency))):
                continue
            points.append((update, accuracy, latency))
    return points


def _pareto_front(points: List[Tuple[float, float, float]]) -> List[Tuple[float, float]]:
    sorted_points = sorted(points, key=lambda p: p[2])  # sort by latency
    best_acc = -float("inf")
    pareto: List[Tuple[float, float]] = []
    for _, acc, lat in sorted_points:
        if acc >= best_acc:
            pareto.append((lat, acc))
            best_acc = acc
    return pareto


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot Pareto front")
    parser.add_argument("--results", type=Path, required=True, help="Path to results.csv (e.g., outputs/<run_dir>/results.csv)")
    parser.add_argument("--out", type=Path, default=Path("outputs/pareto_curve.png"))
    args = parser.parse_args()

    logger = get_logger("plot_results")
    points = _read_results_csv(args.results)
    if not points:
        logger.warning("No datapoints found in %s", args.results)
        return

    pareto = _pareto_front(points)
    latencies = [lat for _, _, lat in points]
    accuracies = [acc for _, acc, _ in points]

    plt.figure(figsize=(6, 4))
    plt.scatter(latencies, accuracies, c="tab:blue", label="Updates")
    if len(pareto) >= 2:
        pareto_lat, pareto_acc = zip(*pareto)
        plt.plot(pareto_lat, pareto_acc, "-o", color="tab:orange", label="Pareto front")

    plt.xlabel("Latency (ms)")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Latency")
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.legend()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout()
    plt.savefig(args.out)
    logger.info("Saved plot to %s", args.out)


if __name__ == "__main__":
    main()
