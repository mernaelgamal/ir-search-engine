import re
import numpy as np

from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer


def tokenize(text):
    """Normalize text and tokenize it consistently."""
    return re.findall(r"\b[a-z0-9]+\b", text.lower())


def build_document_text(document):
    """Combine document title and text."""
    title = document.get("title", "")
    text = document.get("text", "")
    return f"{title} {text}".strip()


class BM25Retriever:
    def __init__(self, corpus, k1=1.5, b=0.75):
        self.ids = list(corpus.keys())

        self.docs = [
            build_document_text(corpus[doc_id])
            for doc_id in self.ids
        ]

        tokenized_docs = [
            tokenize(document)
            for document in self.docs
        ]

        self.model = BM25Okapi(
            tokenized_docs,
            k1=k1,
            b=b
        )

    def search(self, queries, top_k=100):
        results = {}

        for query_id, query_text in queries.items():

            query_tokens = tokenize(query_text)

            scores = self.model.get_scores(query_tokens)

            top_indices = np.argsort(scores)[::-1][:top_k]

            results[str(query_id)] = {
                self.ids[index]: float(scores[index])
                for index in top_indices
                if scores[index] > 0
            }

        return results


class DenseRetriever:
    def __init__(
        self,
        corpus,
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        batch_size=64
    ):
        self.ids = list(corpus.keys())

        self.texts = [
            build_document_text(corpus[doc_id])
            for doc_id in self.ids
        ]

        self.model_name = model_name

        print(f"Loading dense model: {model_name}")

        self.model = SentenceTransformer(model_name)

        print("Encoding corpus documents...")

        self.doc_vecs = self.model.encode(
            self.texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        self.doc_vecs = np.asarray(
            self.doc_vecs,
            dtype=np.float32
        )

    def search(self, queries, top_k=100, batch_size=64):

        query_ids = list(queries.keys())

        query_texts = [
            queries[query_id]
            for query_id in query_ids
        ]

        query_vectors = self.model.encode(
            query_texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True
        )

        query_vectors = np.asarray(
            query_vectors,
            dtype=np.float32
        )

        scores = query_vectors @ self.doc_vecs.T

        results = {}

        for row, query_id in enumerate(query_ids):

            top_indices = np.argsort(
                scores[row]
            )[::-1][:top_k]

            results[str(query_id)] = {
                self.ids[index]: float(scores[row, index])
                for index in top_indices
            }

        return results