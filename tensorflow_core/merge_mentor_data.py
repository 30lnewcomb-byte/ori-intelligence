"""Merge only explicitly human-approved Mentor suggestions into Ori training data.

Ori Mentor outputs are proposals, never training data by default. A human must
mark a row approved and record who verified it plus what was checked before it
can be included in a merged dataset.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_number} is not valid JSON.") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_number} must contain a JSON object.")
        rows.append(row)
    return rows


def fingerprint(prompt: str, answer: str) -> str:
    value = f"{prompt}\n{answer}".encode("utf-8")
    return hashlib.sha256(value).hexdigest()[:16]


def mentor_candidate_is_human_approved(row: dict[str, Any]) -> bool:
    """Require an affirmative review record; model-generated flags do not count by default."""
    verified_by = row.get("verified_by")
    verification_notes = row.get("verification_notes")
    return (
        row.get("human_approved") is True
        and isinstance(verified_by, str)
        and bool(verified_by.strip())
        and isinstance(verification_notes, str)
        and bool(verification_notes.strip())
    )


def merge_rows(
    base: list[dict[str, Any]],
    mentor: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    seen: set[str] = set()
    merged: list[dict[str, Any]] = []
    mentor_added = 0
    mentor_unapproved = 0
    duplicates = 0

    for row in base:
        prompt = str(row.get("input", row.get("prompt", ""))).strip()
        answer = str(row.get("response", row.get("answer", row.get("text", "")))).strip()
        if not prompt or not answer:
            continue
        key = fingerprint(prompt, answer)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        merged.append({
            "input": prompt,
            "response": answer,
            "source": "base",
            "fingerprint": key,
        })

    for row in mentor:
        if not mentor_candidate_is_human_approved(row):
            mentor_unapproved += 1
            continue
        prompt = str(row.get("prompt", "")).strip()
        answer = str(row.get("answer", "")).strip()
        if not prompt or not answer:
            mentor_unapproved += 1
            continue
        key = fingerprint(prompt, answer)
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        merged.append({
            "input": prompt,
            "response": answer,
            "source": "human-approved-mentor",
            "mentor_rationale": str(row.get("mentor_rationale", "")).strip(),
            "verified_by": row["verified_by"].strip(),
            "verification_notes": row["verification_notes"].strip(),
            "fingerprint": key,
        })
        mentor_added += 1

    return merged, {
        "base_examples": len(base),
        "mentor_candidates": len(mentor),
        "mentor_added": mentor_added,
        "mentor_unapproved_or_incomplete": mentor_unapproved,
        "duplicates_skipped": duplicates,
        "merged_examples": len(merged),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="data/ori_training.jsonl")
    parser.add_argument("--mentor", default="artifacts/mentor/mentor_candidates.jsonl")
    parser.add_argument("--output", default="data/ori_training_mentor_merged.jsonl")
    args = parser.parse_args()

    base = load_jsonl(Path(args.base))
    mentor = load_jsonl(Path(args.mentor))
    merged, summary = merge_rows(base, mentor)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        "\n".join(json.dumps(row, ensure_ascii=False) for row in merged) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({**summary, "output": str(output)}, indent=2))


if __name__ == "__main__":
    main()
