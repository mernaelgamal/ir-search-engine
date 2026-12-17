from pathlib import Path
import random

import numpy as np
import pandas as pd

from data_loader import load_data
from query_variations import create_typo_queries, load_human_paraphrases
from retrievers import BM25Retriever, DenseRetriever
from evaluation import evaluate, significance


SEED = 42
TOP_K = 100

PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def prepare_qrels(qrels, query_ids):
    selected_ids = {str(qid) for qid in query_ids}

    return {
        str(qid): {
            str(doc_id): int(relevance)
            for doc_id, relevance in docs.items()
        }
        for qid, docs in qrels.items()
        if str(qid) in selected_ids
    }


def split_train_validation(queries, qrels, validation_ratio=0.2):
    query_ids = sorted(
        set(str(qid) for qid in queries)
        & set(str(qid) for qid in qrels)
    )

    rng = random.Random(SEED)
    rng.shuffle(query_ids)

    validation_size = max(1, int(len(query_ids) * validation_ratio))

    validation_ids = set(query_ids[:validation_size])
    training_ids = set(query_ids[validation_size:])

    train_queries = {
        str(qid): text
        for qid, text in queries.items()
        if str(qid) in training_ids
    }

    validation_queries = {
        str(qid): text
        for qid, text in queries.items()
        if str(qid) in validation_ids
    }

    train_qrels = prepare_qrels(qrels, training_ids)
    validation_qrels = prepare_qrels(qrels, validation_ids)

    return (
        train_queries,
        train_qrels,
        validation_queries,
        validation_qrels
    )


def tune_bm25(corpus, validation_queries, validation_qrels):
    parameter_grid = [
        (k1, b)
        for k1 in [0.6, 1.2, 1.8]
        for b in [0.3, 0.6, 0.9]
    ]

    tuning_rows = []

    best_score = -1
    best_parameters = None

    print("\nStarting BM25 tuning on validation data...")

    for k1, b in parameter_grid:
        print(f"\nTesting BM25: k1={k1}, b={b}")

        retriever = BM25Retriever(corpus, k1=k1, b=b)
        run = retriever.search(validation_queries, top_k=TOP_K)

        metrics = evaluate(
            validation_qrels, run, "BM25", "validation"
        )

        score = metrics["nDCG@10"]

        tuning_rows.append({
            "k1": k1,
            "b": b,
            "nDCG@10": score,
            "MAP": metrics["MAP"],
            "MRR@10": metrics["MRR@10"],
            "Recall@100": metrics["Recall@100"]
        })

        print(f"Validation nDCG@10: {score:.6f}")

        if score > best_score:
            best_score = score
            best_parameters = {"k1": k1, "b": b}

    pd.DataFrame(tuning_rows).to_csv(
        RESULTS_DIR / "bm25_tuning.csv", index=False
    )

    print("\nBest BM25 parameters:")
    print(best_parameters)
    print(f"Best validation nDCG@10: {best_score:.6f}")

    return best_parameters


def main():
    random.seed(SEED)
    np.random.seed(SEED)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("IR ROBUSTNESS EXPERIMENTS")
    print("=" * 60)

    print("\nLoading SciFact dataset...")

    (
        corpus,
        train_queries,
        train_qrels,
        test_queries,
        test_qrels
    ) = load_data()

    print("\nCreating training and validation splits...")

    (
        fit_queries,
        fit_qrels,
        validation_queries,
        validation_qrels
    ) = split_train_validation(train_queries, train_qrels)

    print(f"Training queries: {len(fit_queries)}")
    print(f"Validation queries: {len(validation_queries)}")
    print(f"Test queries: {len(test_queries)}")

    print("\nTuning BM25...")

    best_parameters = tune_bm25(
        corpus, validation_queries, validation_qrels
    )

    print("\nInitializing final retrieval systems...")

    bm25_default = BM25Retriever(corpus, k1=1.5, b=0.75)

    bm25_tuned = BM25Retriever(
        corpus,
        k1=best_parameters["k1"],
        b=best_parameters["b"]
    )

    dense = DenseRetriever(corpus)

    systems = [
        ("BM25-default", bm25_default),
        ("BM25-tuned", bm25_tuned),
        ("Dense", dense)
    ]

    conditions = {
        "original": {str(k): v for k, v in test_queries.items()},
        "typo": {
            str(k): v
            for k, v in create_typo_queries(test_queries, SEED).items()
        }
    }

    paraphrases = load_human_paraphrases()

    if paraphrases:
        normalized = {str(k): v for k, v in paraphrases.items()}
        common_ids = set(conditions["original"]) & set(normalized)

        if common_ids:
            selected_ids = sorted(common_ids)

            conditions["paraphrase"] = {
                qid: normalized[qid] for qid in selected_ids
            }

            # Original queries for exactly the same paraphrase sample.
            conditions["original_49"] = {
                qid: conditions["original"][qid]
                for qid in selected_ids
            }

            print(f"\nParaphrases loaded: {len(selected_ids)}")
            print("A matched original-query subset will be evaluated.")
        else:
            print("\nNo matching paraphrases. Skipping paraphrase test.")
    else:
        print("\nNo paraphrases file. Skipping paraphrase test.")

    metric_rows = []
    significance_rows = []
    saved_runs = {}

    for condition, query_set in conditions.items():

        print("\n" + "-" * 60)
        print(f"Condition: {condition}")
        print("-" * 60)

        condition_qrels = prepare_qrels(test_qrels, query_set.keys())

        if not condition_qrels:
            print("No qrels found. Skipping condition.")
            continue

        for system_name, retriever in systems:

            print(f"\nRunning {system_name}...")

            run = retriever.search(query_set, top_k=TOP_K)

            saved_runs[(system_name, condition)] = run

            metrics = evaluate(
                condition_qrels, run, system_name, condition
            )

            metrics["n_queries"] = len(condition_qrels)
            metric_rows.append(metrics)

            print(f"{system_name} completed.")

        # System comparisons within each condition.
        for system_a, system_b in [
            ("BM25-tuned", "BM25-default"),
            ("BM25-tuned", "Dense")
        ]:
            run_a = saved_runs.get((system_a, condition))
            run_b = saved_runs.get((system_b, condition))

            if run_a is not None and run_b is not None:
                comparison = significance(
                    condition_qrels,
                    run_a,
                    run_b,
                    system_a,
                    system_b
                )
                comparison["condition"] = condition
                significance_rows.append(comparison)

    # Original vs typo: same 300 test queries.
    for system_name, _ in systems:
        original_run = saved_runs.get((system_name, "original"))
        typo_run = saved_runs.get((system_name, "typo"))

        if original_run is not None and typo_run is not None:
            comparison = significance(
                prepare_qrels(test_qrels, conditions["original"].keys()),
                original_run,
                typo_run,
                f"{system_name}-original",
                f"{system_name}-typo"
            )
            comparison["condition"] = "original_vs_typo"
            significance_rows.append(comparison)

    # Original vs paraphrase: exactly the same 49 query IDs.
    for system_name, _ in systems:
        original_run = saved_runs.get((system_name, "original_49"))
        paraphrase_run = saved_runs.get((system_name, "paraphrase"))

        if original_run is not None and paraphrase_run is not None:
            matched_qrels = prepare_qrels(
                test_qrels, conditions["original_49"].keys()
            )

            comparison = significance(
                matched_qrels,
                original_run,
                paraphrase_run,
                f"{system_name}-original",
                f"{system_name}-paraphrase"
            )

            comparison["condition"] = "original_vs_paraphrase"
            significance_rows.append(comparison)

    metrics_df = pd.DataFrame(metric_rows)
    significance_df = pd.DataFrame(significance_rows)

    metrics_df.to_csv(RESULTS_DIR / "metrics.csv", index=False)
    significance_df.to_csv(
        RESULTS_DIR / "significance.csv", index=False
    )

    # Dedicated matched-sample results for easier reporting.
    matched_conditions = ["original_49", "paraphrase"]
    matched_metrics = metrics_df[
        metrics_df["condition"].isin(matched_conditions)
    ].copy()

    matched_metrics.to_csv(
        RESULTS_DIR / "matched_paraphrase_metrics.csv",
        index=False
    )

    matched_significance = significance_df[
        significance_df["condition"] == "original_vs_paraphrase"
    ].copy()

    matched_significance.to_csv(
        RESULTS_DIR / "original_vs_paraphrase_significance.csv",
        index=False
    )

    print("\n" + "=" * 60)
    print("FINAL RESULTS")
    print("=" * 60)

    print("\nRetrieval Metrics:")
    print(metrics_df.to_string(index=False))

    print("\nStatistical Significance:")
    print(significance_df.to_string(index=False))

    print("\nMatched Original vs Paraphrase Results:")
    print(matched_metrics.to_string(index=False))

    print("\nMatched Original vs Paraphrase Significance:")
    print(matched_significance.to_string(index=False))

    print("\nSaved files:")
    print(RESULTS_DIR / "metrics.csv")
    print(RESULTS_DIR / "significance.csv")
    print(RESULTS_DIR / "bm25_tuning.csv")
    print(RESULTS_DIR / "matched_paraphrase_metrics.csv")
    print(RESULTS_DIR / "original_vs_paraphrase_significance.csv")

    print("\nExperiments completed successfully.")


if __name__ == "__main__":
    main()