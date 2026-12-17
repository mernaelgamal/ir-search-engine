# ACL Paper Draft Outline

## Title
Robustness of Lexical and Dense Retrieval to Query Typos and Paraphrases: A SciFact Study

## Abstract (150–200 words)
Write only after experiments. Include the research question, dataset, systems, perturbations, metrics, and actual measured results. Do not insert expected or illustrative numbers.

## 1. Introduction
- Motivation: users submit imperfect or differently phrased queries.
- Research question: How do spelling errors and meaning-preserving paraphrases affect BM25 and dense retrieval on SciFact?
- Contributions: controlled comparison; reproducible perturbation protocol; per-query statistical and error analysis.

## 2. Related Work
At least eight verified, relevant papers. Group into (a) lexical retrieval, (b) dense retrieval, (c) robustness/query perturbations, (d) BEIR/SciFact. Verify every citation and explain how each differs from this study.

## 3. Method
Describe SciFact, BM25, dense encoder, typo generation, human paraphrase validation, and retrieval protocol.

## 4. Experimental Setup
Report exact split, query counts, software versions, hardware, parameters, metrics, and significance test.

## 5. Results
Insert generated metrics table and significance results. Discuss only observed results.

## 6. Ablation Study
Planned: compare BM25 tokenizer variants (lowercasing only vs. punctuation normalization) and dense retrieval with/without title text, changing one factor at a time. Run all variants on the same test queries; do not claim results until executed.

## 7. Error Analysis
Inspect at least three real queries where rankings change. Include original query, perturbed query, relevant document, ranks, and a reasoned explanation.

## 8. Conclusion and Limitations
Answer the research question from measured results. Discuss synthetic typos, paraphrase coverage, and domain limitations.
