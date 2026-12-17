from pathlib import Path
import sys

import pandas as pd
import matplotlib.pyplot as plt

from data_loader import load_data
from retrievers import BM25Retriever
from evaluation import evaluate, per_query_ndcg


PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(exist_ok=True)


def prepare_qrels(qrels, query_ids):
    query_ids = {str(qid) for qid in query_ids}

    return {
        str(qid): {
            str(doc_id): int(score)
            for doc_id, score in docs.items()
        }
        for qid, docs in qrels.items()
        if str(qid) in query_ids
    }


def make_corpus_variant(corpus, variant):
    """
    Create document-field ablations:
    full: title + text
    title_only: title only
    text_only: document text only
    """
    new_corpus = {}

    for doc_id, document in corpus.items():
        title = document.get("title", "")
        text = document.get("text", "")

        if variant == "full":
            new_corpus[doc_id] = {
                "title": title,
                "text": text
            }

        elif variant == "title_only":
            new_corpus[doc_id] = {
                "title": title,
                "text": ""
            }

        elif variant == "text_only":
            new_corpus[doc_id] = {
                "title": "",
                "text": text
            }

        else:
            raise ValueError(f"Unknown variant: {variant}")

    return new_corpus


def run_ablation(corpus, queries, qrels):
    print("\nStarting BM25 ablation study...")

    configurations = [
        ("full", "Title + Text"),
        ("title_only", "Title only"),
        ("text_only", "Text only")
    ]

    rows = []

    for variant, label in configurations:
        print(f"\nRunning ablation: {label}")

        variant_corpus = make_corpus_variant(corpus, variant)

        retriever = BM25Retriever(
            variant_corpus,
            k1=0.6,
            b=0.9
        )

        run = retriever.search(queries, top_k=100)

        metrics = evaluate(
            qrels,
            run,
            system="BM25",
            condition=label
        )

        rows.append(metrics)

        print(
            f"{label}: "
            f"nDCG@10={metrics['nDCG@10']:.6f}, "
            f"MAP={metrics['MAP']:.6f}"
        )

    dataframe = pd.DataFrame(rows)
    output_path = RESULTS_DIR / "ablation_metrics.csv"
    dataframe.to_csv(output_path, index=False)

    print(f"\nAblation results saved to: {output_path}")

    return dataframe


def run_error_analysis(corpus, queries, qrels):
    print("\nStarting error analysis...")

    retriever = BM25Retriever(
        corpus,
        k1=0.6,
        b=0.9
    )

    run = retriever.search(queries, top_k=100)

    scores = per_query_ndcg(qrels, run)

    rows = []

    for query_id, query_text in queries.items():
        query_id = str(query_id)

        retrieved_ids = list(run.get(query_id, {}).keys())
        relevant_docs = qrels.get(query_id, {})

        top_ids = retrieved_ids[:5]

        top_titles = [
            corpus.get(doc_id, {}).get("title", "")
            for doc_id in top_ids
        ]

        relevant_ids = [
            doc_id
            for doc_id, relevance in relevant_docs.items()
            if relevance > 0
        ]

        rows.append({
            "query_id": query_id,
            "query": query_text,
            "nDCG@10": scores.get(query_id, 0.0),
            "top_5_document_ids": " | ".join(top_ids),
            "top_5_titles": " | ".join(top_titles),
            "relevant_document_ids": " | ".join(relevant_ids),
            "relevant_documents_found_in_top_5": sum(
                1 for doc_id in top_ids
                if doc_id in relevant_ids
            )
        })

    dataframe = pd.DataFrame(rows)
    dataframe = dataframe.sort_values(
        "nDCG@10",
        ascending=True
    )

    output_path = RESULTS_DIR / "error_analysis.csv"
    dataframe.to_csv(output_path, index=False)

    print("\nLowest-performing queries:")
    print(
        dataframe[
            ["query_id", "nDCG@10", "query"]
        ].head(10).to_string(index=False)
    )

    print(f"\nError analysis saved to: {output_path}")

    return dataframe


def create_plots(ablation_dataframe):
    print("\nCreating result plots...")

    plt.figure(figsize=(9, 5))

    plt.bar(
        ablation_dataframe["condition"],
        ablation_dataframe["nDCG@10"]
    )

    plt.title("BM25 Ablation Study - nDCG@10")
    plt.xlabel("Document representation")
    plt.ylabel("nDCG@10")
    plt.ylim(0, 1)
    plt.tight_layout()

    plot_path = RESULTS_DIR / "ablation_ndcg.png"
    plt.savefig(plot_path, dpi=300)
    plt.close()

    print(f"Ablation plot saved to: {plot_path}")


def main():
    print("=" * 60)
    print("ABLATION STUDY AND ERROR ANALYSIS")
    print("=" * 60)

    (
        corpus,
        train_queries,
        train_qrels,
        test_queries,
        test_qrels
    ) = load_data()

    qrels = prepare_qrels(
        test_qrels,
        test_queries.keys()
    )

    ablation_dataframe = run_ablation(
        corpus,
        test_queries,
        qrels
    )

    error_dataframe = run_error_analysis(
        corpus,
        test_queries,
        qrels
    )

    create_plots(ablation_dataframe)

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED")
    print("=" * 60)

    print("\nGenerated files:")
    print("- results/ablation_metrics.csv")
    print("- results/error_analysis.csv")
    print("- results/ablation_ndcg.png")


if __name__ == "__main__":
    main()