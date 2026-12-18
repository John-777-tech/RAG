"""Post-hoc audit of comparator wins. Never expose references to the selector."""

from benchmark.score_bridge_parent_navigation import OUT, V7, read_json, write_json


def audit():
    pools = read_json(V7 / "pool_audit.json")
    result = {}
    for dataset, archive in pools.items():
        pool = {r["question_index"]: r["pool"] for r in archive["rows"]}
        paired = read_json(OUT / dataset / "paired.json")
        counts = {"no_distinct_reference_terms": [], "more_reference_terms_available_in_pool": [],
                  "all_distinct_reference_terms_visible": [], "pool_cannot_improve_literal_coverage": []}
        for row in paired:
            if row["rouge1"]["v8"] + 1e-10 >= row["rouge1"]["baseline"]:
                continue
            i, cov = row["index"], row["coverage"]["v8"]
            if cov is None:
                reason = "no_distinct_reference_terms"
            elif pool[i] > cov + 1e-10:
                reason = "more_reference_terms_available_in_pool"
            elif cov >= 1 - 1e-10:
                reason = "all_distinct_reference_terms_visible"
            else:
                reason = "pool_cannot_improve_literal_coverage"
            counts[reason].append(i)
        result[dataset] = counts
    write_json(OUT / "loss_audit.json", result)
    return result


if __name__ == "__main__":
    print({k: {g: len(v) for g, v in counts.items()} for k, counts in audit().items()})
