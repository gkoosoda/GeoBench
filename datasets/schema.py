"""Optional v0.2 fields for legacy records, strict requirements for releases."""

import re
from urllib.parse import urlsplit

LEVELS = {f"L{i}" for i in range(1, 6)}
DOMAINS = {"CORE", "RELATED", "OUT_OF_SCOPE", "NEEDS_EXPERT_REVIEW"}
STATUSES = {"audited", "expert_validated", "needs_review", "excluded"}
REQUIRED = {
    "subcategory",
    "domain",
    "competency_level",
    "validation_status",
    "metadata",
    "source_page",
    "source_quote",
    "quantity",
    "unit",
}
TEXT_FIELDS = {
    "subcategory",
    "source_quote",
    "quantity",
    "unit",
    "topic",
    "source_document",
    "source_revision",
    "chapter",
    "basis",
    "external_knowledge",
    "section",
    "source",
}


def validate_extensions(row):
    meta = row.get("metadata", {})
    if not isinstance(meta, dict):
        raise ValueError("metadata must be an object")
    for obj in (row, meta):
        for key in TEXT_FIELDS & obj.keys():
            if (
                row.get("type") == "conceptual"
                and key in ("unit", "quantity")
                and obj[key] is None
            ):
                continue
            if not isinstance(obj[key], str) or not obj[key].strip():
                raise ValueError(f"Invalid {key}")
        for key in ("source_page", "printed_page"):
            if key in obj and (type(obj[key]) is not int or obj[key] < 1):
                raise ValueError(f"Invalid {key}")
        for key, allowed in (
            ("review_recommendation", {"KEEP", "KEEP_REVIEW", "EXCLUDE"}),
            ("domain", DOMAINS),
            ("competency_level", LEVELS),
            ("validation_status", STATUSES),
            ("dataset_version", {"0.2"}),
        ):
            if key in obj and (
                not isinstance(obj[key], str) or obj[key] not in allowed
            ):
                raise ValueError(f"Invalid {key}")
        if "source_sha256" in obj and (
            not isinstance(obj["source_sha256"], str)
            or not re.fullmatch("[0-9a-f]{64}", obj["source_sha256"])
        ):
            raise ValueError("Invalid source_sha256")
        if "source_url" in obj:
            url = obj["source_url"]
            if (
                not isinstance(url, str)
                or urlsplit(url).scheme not in {"http", "https"}
                or not urlsplit(url).hostname
            ):
                raise ValueError("Invalid source_url")
            page = obj.get("source_page", row.get("source_page"))
            if (
                page
                and urlsplit(url).fragment.startswith("page=")
                and urlsplit(url).fragment != f"page={page}"
            ):
                raise ValueError("Inconsistent source page")
        if row["type"] == "numerical":
            for key in ("quantity", "unit"):
                if key in obj and obj[key] != row["expected_answer"][key]:
                    raise ValueError(f"Inconsistent {key}")
    for key in (
        REQUIRED
        | TEXT_FIELDS
        | {
            "review_recommendation",
            "source_url",
            "printed_page",
            "source_sha256",
            "dataset_version",
        }
    ):
        if key in row and key in meta and meta[key] != row[key]:
            raise ValueError(f"Conflicting metadata.{key}")
    if row["type"] == "conceptual":
        for field in ("assumptions", "solution_steps"):
            if field in row and (
                not isinstance(row[field], list)
                or not row[field]
                or not all(isinstance(x, str) and x.strip() for x in row[field])
            ):
                raise ValueError(f"Invalid {field}")
        if row.get("reference_formula") is not None and (
            not isinstance(row["reference_formula"], str)
            or not row["reference_formula"].strip()
        ):
            raise ValueError("Invalid reference_formula")
    if "dataset_version" in row:
        if (
            REQUIRED - row.keys()
            or {
                "source_sha256",
                "source_url",
                "source_document",
                "chapter",
                "printed_page",
                "source_page",
                "source_quote",
            }
            - meta.keys()
        ):
            raise ValueError("Incomplete v0.2 provenance")
        if (
            row.get("review_recommendation") == "EXCLUDE"
            or row["domain"] not in {"CORE", "RELATED"}
            or row["validation_status"] not in {"audited", "expert_validated"}
        ):
            raise ValueError("Ineligible for active v0.2 dataset")
