from pathlib import Path

from beir import util
from beir.datasets.data_loader import GenericDataLoader


PROJECT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_DIR / "data"

DATASET = "scifact"

URL = (
    "https://public.ukp.informatik.tu-darmstadt.de/"
    f"thakur/BEIR/datasets/{DATASET}.zip"
)


def load_data():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Preparing SciFact dataset...")

    dataset_path = util.download_and_unzip(
        URL,
        str(DATA_DIR)
    )

    print("Loading training split...")

    train_loader = GenericDataLoader(
        data_folder=dataset_path
    )

    corpus, all_train_queries, train_qrels = train_loader.load(
        split="train"
    )

    print("Loading test split...")

    test_loader = GenericDataLoader(
        data_folder=dataset_path
    )

    _, all_test_queries, test_qrels = test_loader.load(
        split="test"
    )

    # BEIR qrels are dictionaries, not DataFrames.
    train_queries = {
        str(qid): text
        for qid, text in all_train_queries.items()
        if str(qid) in train_qrels
    }

    test_queries = {
        str(qid): text
        for qid, text in all_test_queries.items()
        if str(qid) in test_qrels
    }

    # Normalize qrels query IDs.
    train_qrels = {
        str(qid): docs
        for qid, docs in train_qrels.items()
    }

    test_qrels = {
        str(qid): docs
        for qid, docs in test_qrels.items()
    }

    if not corpus:
        raise ValueError("SciFact corpus is empty.")

    if not train_queries or not test_queries:
        raise ValueError(
            "Training or test queries are empty."
        )

    print("\nDataset loaded successfully!")
    print(f"Corpus documents: {len(corpus)}")
    print(f"Training queries: {len(train_queries)}")
    print(f"Test queries: {len(test_queries)}")
    print(f"Training qrels: {len(train_qrels)}")
    print(f"Test qrels: {len(test_qrels)}")

    return (
        corpus,
        train_queries,
        train_qrels,
        test_queries,
        test_qrels
    )
