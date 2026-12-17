from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

METRICS = [
    "nDCG@10",
    "MRR@10",
    "Recall@100",
    "MAP"
]


def main():

    metrics_path = RESULTS_DIR / "metrics.csv"

    if not metrics_path.exists():
        raise SystemExit(
            "Results not found. Run run_experiments.py first."
        )

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(metrics_path)

    required_columns = {
        "system",
        "condition",
        *METRICS
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns in metrics.csv: {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError("metrics.csv contains no results.")

    print("Generating retrieval performance figures...")

    for metric in METRICS:

        pivot_df = df.pivot(
            index="condition",
            columns="system",
            values=metric
        )

        ax = pivot_df.plot(
            kind="bar",
            figsize=(9, 5),
            width=0.75
        )

        ax.set_title(
            f"{metric} by Query Condition",
            fontsize=13
        )

        ax.set_ylabel(metric)
        ax.set_xlabel("Query Condition")

        ax.set_ylim(bottom=0)

        ax.legend(
            title="Retrieval System"
        )

        plt.xticks(rotation=0)
        plt.tight_layout()

        output_path = (
            FIGURES_DIR /
            f"{metric.replace('@', '_')}.png"
        )

        plt.savefig(
            output_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()

        print(f"Saved: {output_path.name}")

    print("\nAll figures generated successfully.")


if __name__ == "__main__":
    main()