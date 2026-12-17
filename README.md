# Robustness of Information Retrieval Systems to Query Variations

**A comparative study of BM25 and dense retrieval on BEIR SciFact**

Reda Mohamed Abdelsamee Mohamed Elqablawy, Merna Hany Ali Mostafa Elgamal,
Seif El-Islam Adel Basiony Salem, Gamila Mohamed Ahmed Mohamed Tawfik,
Ziad Asaad Awad Abdelmoneim Ahmed, Farah Ehab Mahmoud Ibrahim El-Sherbiny

Faculty of Artificial Intelligence, Kafr El-Sheikh National University

This repository holds the code, the paraphrase set and the result files behind
the paper. Running one command regenerates every table in it.

The study asks how two retrieval families hold up when users phrase the same
need differently. It compares BM25 at its default parameters (k1 = 1.5,
b = 0.75) and at parameters tuned on a validation split (k1 = 0.6, b = 0.9)
against a dense retriever built on `all-MiniLM-L6-v2`, under three query
conditions: the original SciFact claims, the same claims carrying a
character-level typo, and 49 matched meaning-preserving paraphrases. Metrics
are nDCG@10, MAP, MRR@10 and Recall@100, and every comparison is a paired
two-sided t-test on per-query nDCG@10.

Headline results: typos cost every system a statistically significant amount
of nDCG@10; the 49 matched paraphrases do not produce a statistically
significant difference for any system; tuned BM25 gives the best nDCG@10 on
the full test set while dense retrieval gives the best Recall@100; and a BM25
index over titles plus text beats either field alone.

## Requirements

- Python 3.12 (the results were produced with Python 3.12.8)
- About 4 GB of disk: the SciFact archive, the MiniLM weights, PyTorch
- No GPU. Everything runs on a laptop CPU
- Roughly 10 to 20 minutes for the full pipeline, most of it spent embedding
  5,183 documents

## Setup

```bash
git clone https://github.com/mernaelgamal/ir-search-engine.git
cd ir-search-engine

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

Every dependency is pinned in `requirements.txt`. On a CPU-only machine,
installing torch from the CPU index first avoids about 2.5 GB of CUDA
libraries; the comment at the top of that file shows the two commands.

## One command

```bash
python src/run_all.py
```

That is the whole reproduction. It downloads SciFact on first use, tunes BM25
on the validation split, builds the BM25 and dense indexes, runs all three
systems over all query conditions, computes the metrics, runs the paired
tests, performs the ablation and the error analysis, and writes the figures.
Everything lands in `results/`.

`src/run_all.py` is a driver only. It calls the three experiment scripts in
order and contains no experiment logic of its own. To run the stages by hand:

```bash
python src/run_experiments.py
python src/ablation_error_analysis.py
python src/plot_results.py
```

`run_experiments.py` must run first, because `plot_results.py` reads the
`metrics.csv` it writes.

## What each script does, and which paper table it produces

| Script | What it does | Files it writes | Paper table |
|---|---|---|---|
| `src/data_loader.py` | Downloads the BEIR SciFact archive into `data/scifact/` and loads the corpus with the train and test splits. Prints the corpus and query counts. | `data/scifact/` (cached) | Table 1 |
| `src/query_variations.py` | Library, no output. Generates the typo queries deterministically and loads the paraphrase JSONL. | none | Section 3.3 |
| `src/retrievers.py` | Library, no output. `BM25Retriever` (rank_bm25 `BM25Okapi`) and `DenseRetriever` (`all-MiniLM-L6-v2`, normalised embeddings, dot product). | none | Section 3.2 |
| `src/evaluation.py` | Library, no output. Wraps `ir_measures` for the four metrics and `scipy.stats.ttest_rel` for the paired tests. | none | Sections 3.4, 3.5 |
| `src/run_experiments.py` | Splits the training queries, runs the 3 x 3 BM25 grid on validation, then runs all three systems over original, typo and paraphrase queries and computes metrics and significance. | `results/bm25_tuning.csv`, `results/metrics.csv`, `results/significance.csv`, `results/matched_paraphrase_metrics.csv`, `results/original_vs_paraphrase_significance.csv` | Tables 2, 3, 4, 5, 6 |
| `src/ablation_error_analysis.py` | Runs BM25 over title+text, title only and text only; then lists per-query nDCG@10 with the top-5 retrieved titles for the error analysis; then draws the ablation bar chart. | `results/ablation_metrics.csv`, `results/error_analysis.csv`, `results/ablation_ndcg.png` | Table 7, Section 6 |
| `src/plot_results.py` | Draws one bar chart per metric from `metrics.csv`, systems grouped by query condition. | `results/figures/nDCG_10.png`, `MRR_10.png`, `Recall_100.png`, `MAP.png` | figures |
| `src/prepare_paraphrases.py` | One-time authoring step. Samples 50 test queries into a review sheet. Not needed to reproduce; the finished paraphrases are committed. | `results/paraphrases_to_review.csv` | Section 3.3 |
| `src/create_paraphrases_jsonl.py` | One-time authoring step. Writes the 49 approved paraphrases to `data/queries_paraphrases.jsonl`, skipping query 1270. Not needed to reproduce. | `data/queries_paraphrases.jsonl` | Section 3.3 |
| `src/run_all.py` | Driver. Runs `run_experiments.py`, then `ablation_error_analysis.py`, then `plot_results.py`. | all of the above | all |

The paraphrase experiment needs `data/queries_paraphrases.jsonl`, one JSON
object per line with the fields `query_id`, `original_query`, `paraphrase`,
`verified` and `ai_assisted`. It ships with the repository. The extension
matters: `run_experiments.py` looks for exactly `queries_paraphrases.jsonl`.
If your copy ends in `.json`, rename it, because otherwise the script prints
"No paraphrase file found", skips the paraphrase conditions, and never writes
the Table 5 and Table 6 files.

## What is in `results/`

These files are the numbers reported in the paper. They are committed so a
reader can compare their own run against them.

| File | Contents | Paper table |
|---|---|---|
| `metrics.csv` | Every system in every condition: nDCG@10, MAP, MRR@10, Recall@100, and the query count. Conditions are `original` (300 queries), `typo` (300), `original_49` and `paraphrase` (49 each). | Tables 2, 3, 5 |
| `significance.csv` | Paired two-sided t-tests on per-query nDCG@10: t, p, and the mean difference (a minus b). Holds the within-condition system comparisons and the original-versus-typo comparisons. | Table 2 footnote, Section 4.1, Table 4 |
| `bm25_tuning.csv` | The 3 x 3 validation grid with all four metrics. The selected configuration is k1 = 0.6, b = 0.9. | Section 3.2 |
| `matched_paraphrase_metrics.csv` | The 49-pair subset only: the same 49 queries under the original wording and under the paraphrase. | Table 5 |
| `original_vs_paraphrase_significance.csv` | The three paired tests for original versus paraphrase on those 49 pairs. | Table 6 |
| `error_analysis.csv` | All 300 test queries with per-query nDCG@10, the top-5 retrieved document ids and titles, the relevant document ids, and how many relevant documents reached the top 5. Sorted worst first. 58 queries score zero. | Section 6 |
| `ablation_metrics.csv` | BM25 over title+text, title only and text only, all four metrics. | Table 7 |

## Published results

nDCG@10 on the 300 original and the 300 typo queries. The typo rows drop by
0.0274, 0.0442 and 0.0302 respectively, all significant at 0.05.

| System | Original nDCG@10 | Typo nDCG@10 | MAP (original) | MRR@10 (original) | Recall@100 (original) |
|---|---|---|---|---|---|
| BM25 default | 0.6524 | 0.6250 | 0.6133 | 0.6186 | 0.8731 |
| BM25 tuned | 0.6668 | 0.6226 | 0.6292 | 0.6360 | 0.8797 |
| Dense | 0.6451 | 0.6149 | 0.6031 | 0.6047 | 0.9250 |

Paired tests: tuned versus default BM25 on original queries, p = 0.0467;
tuned BM25 versus dense, p = 0.2884.

The 49 matched paraphrase pairs, nDCG@10:

| System | Original wording | Paraphrase | Mean difference | p |
|---|---|---|---|---|
| BM25 default | 0.7081 | 0.7082 | -0.000100 | 0.996264 |
| BM25 tuned | 0.7151 | 0.6846 | 0.030520 | 0.230091 |
| Dense | 0.7329 | 0.7342 | -0.001335 | 0.948427 |

BM25 ablation on the 300 original queries:

| Indexed fields | nDCG@10 | MAP |
|---|---|---|
| Title + text | 0.6668 | 0.6292 |
| Title only | 0.4172 | 0.3865 |
| Text only | 0.6381 | 0.5986 |

The 49-query numbers are not comparable with the 300-query numbers: they are a
different query subset.

## Settings fixed in the code

| Setting | Value | Where |
|---|---|---|
| Random seed | 42 | `SEED` in `run_experiments.py`, `query_variations.py`, `prepare_paraphrases.py` |
| BM25 default | k1 = 1.5, b = 0.75 | `run_experiments.py` |
| BM25 grid | k1 in {0.6, 1.2, 1.8}, b in {0.3, 0.6, 0.9} | `tune_bm25` |
| BM25 tuned | k1 = 0.6, b = 0.9 | selected on validation, written to `bm25_tuning.csv` |
| Validation split | 20% of the 809 official training queries (161 queries), seeded shuffle | `split_train_validation` |
| Dense model | `sentence-transformers/all-MiniLM-L6-v2` | `retrievers.py` |
| Similarity | dot product on L2-normalised embeddings | `DenseRetriever.search` |
| Retrieval depth | top 100 documents per query | `TOP_K` |
| Metrics | nDCG@10, MAP, MRR@10, Recall@100 | `evaluation.py` |
| Test | paired two-sided t-test on per-query nDCG@10, alpha = 0.05 | `evaluation.significance` |
| Tokenisation | lowercase, then runs of letters and digits | `retrievers.tokenize` |
| Indexed text for BM25 | title and text concatenated | `retrievers.build_document_text` |

The test set is never used for tuning. `tune_bm25` sees only the validation
queries, and the test split is loaded afterwards.

## Reproducibility notes

These are the details a reader needs to interpret a re-run, and the places
where a reimplementation can legitimately differ.

**The typo generator applies exactly one edit per query.** One word of at least
five letters is chosen, and one character is deleted, replaced, or swapped with
its neighbour, never touching the first or last letter of the word. Of the 300
test queries, 297 are modified. Queries 238, 239 and 569 come out unchanged:
the transposition branch can pick two identical adjacent letters, as in
"Cells", "appearance" and "tissue", which leaves the word as it was.

**The typo strings depend on query order.** `create_typo_queries` draws from a
single seeded random stream in the order the loader returns queries. That is
reproducible for a fixed loader and a fixed dataset file, and it is why seed 42
is pinned everywhere. It also means that changing the query order would change
every typo query and every number in the typo condition. Reversing the query
order, for example, changes 295 of the 300 typo strings.

**BM25 is rank_bm25's `BM25Okapi`.** Its inverse document frequency differs
slightly from Lucene's, so absolute scores and rankings can differ from a
Pyserini or Lucene implementation of the same k1 and b. Documents are indexed
as title plus text, depth is 100, and documents scoring zero are dropped from
the run.

**The ablation reuses the tuned parameters.** `ablation_error_analysis.py`
hard-codes k1 = 0.6 and b = 0.9 rather than reading `bm25_tuning.csv`. That
matches the tuned system in the main experiment, and it means the Title + Text
row reproduces the BM25 tuned row exactly.

**The validation ratio is not published in the paper.** The code uses 20% of
the training queries, which gives 161 validation and 648 fitting queries. The
paper reports the selected configuration but not the ratio, so a reader who
changes the ratio may select different parameters.

**A non-significant test is not evidence of equivalence.** With 49 paraphrase
pairs the tests have little power. The paper says so, and the code reports p
values without interpreting them.

## AI use and the paraphrase set

The 49 paraphrases were generated with AI assistance and reviewed and approved
by the project author. They were not independently validated by domain
experts, so their meaning preservation is an intended property, not an
established fact. The file records this per row with `ai_assisted: true` and
`reviewed: true`.

Query 1270 is excluded. It was drawn in the 50-query review sample but has no
paraphrase, so the matched set is 49 pairs. `create_paraphrases_jsonl.py` also
skips it explicitly.

The rest of the study uses no generative model: BM25 is lexical, and the dense
retriever is an off-the-shelf sentence embedding model used without training.

## Data

SciFact comes from BEIR and is downloaded automatically on first run:

- <https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip>
- 5,183 documents, 809 training queries, 300 test queries, 1,109 in total

`data/scifact.zip` and the extracted `data/scifact/` directory are not
committed: they are public and re-downloadable, and keeping them out keeps the
repository small. `data/queries_paraphrases.jsonl` is committed, because it is
this project's own data.

If you cite the dataset, cite Wadden et al. (2020) for SciFact and Thakur et
al. (2021) for BEIR.

## Environment

All experiments were run on an HP Victus laptop running Windows 11 with
Python 3.12.8. No GPU was used. Exact library versions are pinned in
`requirements.txt`.

## Licence

MIT, see `LICENSE`.
