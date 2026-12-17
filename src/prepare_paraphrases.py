from pathlib import Path
import pandas as pd

from data_loader import load_data


PROJECT_DIR = Path(__file__).resolve().parent.parent
RESULTS_DIR = PROJECT_DIR / "results"
DATA_DIR = PROJECT_DIR / "data"

SEED = 42
SAMPLE_SIZE = 50


def main():
    print("Loading SciFact test queries...")

    (
        corpus,
        train_queries,
        train_qrels,
        test_queries,
        test_qrels
    ) = load_data()

    dataframe = pd.DataFrame([
        {
            "query_id": str(query_id),
            "original_query": query_text
        }
        for query_id, query_text in test_queries.items()
    ])

    dataframe = dataframe.sample(
        n=min(SAMPLE_SIZE, len(dataframe)),
        random_state=SEED
    ).sort_values("query_id")

    dataframe["paraphrase"] = ""
    dataframe["meaning_preserved"] = ""
    dataframe["reviewed"] = ""

    output_path = RESULTS_DIR / "paraphrases_to_review.csv"

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig"
    )

    print("\nParaphrase review file created!")
    print(f"Selected queries: {len(dataframe)}")
    print(f"File: {output_path}")
    print("\nOpen the CSV and complete:")
    print("1. paraphrase")
    print("2. meaning_preserved: yes/no")
    print("3. reviewed: yes")


if __name__ == "__main__":
    main()