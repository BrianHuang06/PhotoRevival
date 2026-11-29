"""Apply a complete paged assistant review without changing prior decisions."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

from photo_revival.datasets import REVIEW_FIELDS, read_csv, write_csv
from photo_revival.paths import PROJECT_ROOT


PAGE_RE = re.compile(r"^- (train|validation) (\d{3}) rejects: (.*)$")
DATASET_ID_RE = re.compile(r"clean_near_\d{6}")


def apply_review_batches(
    candidates_path: Path,
    reviews_path: Path,
    batches_path: Path,
    *,
    page_size: int = 16,
    reviewer: str = "Codex 2026-09-07",
) -> dict[str, int]:
    """Fill only blank decisions after proving every candidate page was reviewed."""
    candidates = read_csv(candidates_path)
    reviews = read_csv(reviews_path)
    if not candidates or not reviews:
        raise ValueError("Candidate and review CSV files must not be empty")
    if page_size < 1:
        raise ValueError("page_size must be positive")

    page_rejects: dict[tuple[str, int], set[str]] = {}
    for line in batches_path.read_text(encoding="utf-8").splitlines():
        match = PAGE_RE.fullmatch(line.strip())
        if not match:
            continue
        split, page_text, payload = match.groups()
        key = (split, int(page_text))
        if key in page_rejects:
            raise ValueError(f"Duplicate review page: {key}")
        page_rejects[key] = set(DATASET_ID_RE.findall(payload))

    by_split: dict[str, list[dict[str, str]]] = {"train": [], "validation": []}
    for row in candidates:
        split = row["split"]
        if split not in by_split:
            raise ValueError(f"Review candidates must be train/validation: {row['dataset_id']}")
        by_split[split].append(row)

    current_decisions = {row["dataset_id"]: row["target_approved"].strip() for row in reviews}
    all_pages = set()
    expected_pages = set()
    for split, rows in by_split.items():
        for offset in range(0, len(rows), page_size):
            all_pages.add((split, offset // page_size + 1))
            page_rows = rows[offset:offset + page_size]
            if any(not current_decisions.get(row["dataset_id"], "") for row in page_rows):
                expected_pages.add((split, offset // page_size + 1))
    missing_pages = expected_pages - page_rejects.keys()
    invalid_pages = page_rejects.keys() - all_pages
    if missing_pages or invalid_pages:
        raise ValueError(
            f"Review page coverage mismatch; missing={sorted(missing_pages)}, invalid={sorted(invalid_pages)}"
        )

    candidate_ids = {row["dataset_id"] for row in candidates}
    reject_ids = set().union(*page_rejects.values()) if page_rejects else set()
    unknown_rejects = reject_ids - candidate_ids
    if unknown_rejects:
        raise ValueError(f"Unknown rejected IDs: {sorted(unknown_rejects)}")

    review_ids = [row["dataset_id"] for row in reviews]
    if len(review_ids) != len(set(review_ids)) or set(review_ids) != candidate_ids:
        raise ValueError("reviews.csv must contain each candidate exactly once")

    changed = Counter()
    approve_note = (
        "Paged contact-sheet visual review: coherent photographic target without prominent local "
        "surface damage at review scale; assistant-reviewed training candidate, not human gold."
    )
    reject_note = (
        "Paged contact-sheet visual review: excluded for visible damage, severe blur/fading, "
        "non-photographic or document content, composite/stereo layout, unsuitable framing, or "
        "a visual near-duplicate; see assistant_review_batches.md."
    )
    for row in reviews:
        if row["target_approved"].strip():
            changed["preserved"] += 1
            continue
        approved = row["dataset_id"] not in reject_ids
        row.update(
            target_approved="1" if approved else "0",
            reviewer=reviewer,
            review_method="assistant_visual",
            notes=approve_note if approved else reject_note,
        )
        changed["approved" if approved else "rejected"] += 1

    write_csv(reviews_path, reviews, REVIEW_FIELDS)
    changed["total"] = len(reviews)
    changed["listed_rejects"] = len(reject_ids)
    return dict(changed)


def main() -> None:
    work_dir = PROJECT_ROOT / "data/work/markedimages_v1"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidates", type=Path, default=work_dir / "candidates.csv")
    parser.add_argument("--reviews", type=Path, default=work_dir / "reviews.csv")
    parser.add_argument("--batches", type=Path, default=work_dir / "assistant_review_batches.md")
    parser.add_argument("--page-size", type=int, default=16)
    args = parser.parse_args()
    print(apply_review_batches(args.candidates, args.reviews, args.batches, page_size=args.page_size))


if __name__ == "__main__":
    main()
