import math
import ir_measures
from ir_measures import nDCG, MAP, MRR, Recall


METRICS = [
    nDCG @ 10,
    MAP,
    MRR @ 10,
    Recall @ 100
]


def evaluate(qrels, run, system, condition):
    values = ir_measures.calc_aggregate(
        METRICS,
        qrels,
        run
    )

    return {
        "system": system,
        "condition": condition,
        "nDCG@10": float(values[nDCG @ 10]),
        "MAP": float(values[MAP]),
        "MRR@10": float(values[MRR @ 10]),
        "Recall@100": float(values[Recall @ 100])
    }


def per_query_ndcg(qrels, run):
    results = ir_measures.iter_calc(
        [nDCG @ 10],
        qrels,
        run
    )

    scores = {
        str(query_id): 0.0
        for query_id in qrels
    }

    for result in results:
        scores[str(result.query_id)] = float(result.value)

    return scores


def significance(qrels, run_a, run_b, label_a, label_b):
    from scipy.stats import ttest_rel

    scores_a = per_query_ndcg(qrels, run_a)
    scores_b = per_query_ndcg(qrels, run_b)

    query_ids = sorted(qrels.keys())

    values_a = [scores_a[qid] for qid in query_ids]
    values_b = [scores_b[qid] for qid in query_ids]

    differences = [
        a - b for a, b in zip(values_a, values_b)
    ]

    if len(query_ids) < 2:
        statistic = None
        p_value = None

    elif all(math.isclose(x, 0.0) for x in differences):
        statistic = 0.0
        p_value = 1.0

    else:
        result = ttest_rel(
            values_a,
            values_b,
            alternative="two-sided"
        )

        statistic = (
            float(result.statistic)
            if math.isfinite(result.statistic)
            else None
        )

        p_value = (
            float(result.pvalue)
            if math.isfinite(result.pvalue)
            else None
        )

    return {
        "comparison": f"{label_a} vs {label_b}",
        "n_queries": len(query_ids),
        "t": statistic,
        "p_value": p_value,
        "mean_delta_a_minus_b": (
            float(sum(differences) / len(differences))
            if differences else None
        )
    }
