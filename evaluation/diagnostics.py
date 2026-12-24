from collections import Counter

MANUAL = {
    "conceptual",
    "formula_selection",
    "mathematical",
    "unit_conversion",
    "input_utilization",
    "reasoning",
}


def error_counts(results, failures):
    """Manual labels are multi-valued. Never infer a cause from a wrong number."""
    counts = Counter(dict.fromkeys(MANUAL | {"parsing", "api", "unclassified"}, 0))
    counts["api"] = len(failures)
    for row in results:
        labels = row.get("error_categories", [])
        if not isinstance(labels, list) or any(
            not isinstance(x, str) or x not in MANUAL for x in labels
        ):
            raise ValueError("Invalid manual error categories")
        counts.update(set(labels))
        if row["parse_error"]:
            counts["parsing"] += 1
        elif not row["is_correct"] and not labels:
            counts["unclassified"] += 1
    return dict(sorted(counts.items()))
