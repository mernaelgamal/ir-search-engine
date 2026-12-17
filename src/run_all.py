"""Driver only: runs the project's stage scripts in the order they depend on.

    python src/run_all.py

This file contains no experiment logic and does not modify any other script.
Each stage is one of the project's own scripts, run exactly as if you had
called it yourself:

    run_experiments.py           BM25 tuning, retrieval, metrics, significance
    ablation_error_analysis.py   title/text ablation, error analysis, ablation figure
    plot_results.py              per-metric figures built from metrics.csv

Keep this file in src/. The scripts import each other by module name
("from data_loader import load_data"), which works because Python puts the
script's own directory on the import path, so run it from the repository root
as shown above.

Stage 1 must run first: it writes metrics.csv, which plot_results.py reads.
ablation_error_analysis.py reloads the corpus independently, so it does not
depend on stage 1's files, only on the dataset.
"""

from ablation_error_analysis import main as run_ablation_and_errors
from plot_results import main as run_figures
from run_experiments import main as run_experiments


def main():
    print("\n### Stage 1 of 3: run_experiments.py")
    run_experiments()

    print("\n### Stage 2 of 3: ablation_error_analysis.py")
    run_ablation_and_errors()

    print("\n### Stage 3 of 3: plot_results.py")
    run_figures()

    print("\nAll stages finished. Results are in results/")


if __name__ == "__main__":
    main()
