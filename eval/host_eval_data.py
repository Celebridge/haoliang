"""Load user-supplied evaluation inputs and build a temporary training fold."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from haoliang.reader_config import ReaderConfig
from haoliang.term_store import save_terms
from haoliang.terms import new_term, record_evidence

GOLD_TIME = "2000-01-01T00:00:00+00:00"


@dataclass(frozen=True)
class Label:
    draft_id: str
    term: str
    action: str


def evaluation_time(value: str) -> datetime:
    result = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
    if result.tzinfo is None:
        raise ValueError("evaluation time must include a time zone")
    return result


def load_drafts(path: Path) -> list[dict]:
    drafts = []
    seen: set[str] = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{number}: invalid draft JSON") from exc
        if (
            not isinstance(row, dict)
            or not isinstance(row.get("id"), str)
            or not row["id"].strip()
            or not isinstance(row.get("text"), str)
            or not row["text"].strip()
        ):
            raise ValueError(f"{path}:{number}: draft requires non-empty string id and text")
        if row.get("domain") is not None and not isinstance(row["domain"], str):
            raise TypeError(f"{path}:{number}: draft domain must be a string")
        draft_id = row["id"]
        if draft_id in seen:
            raise ValueError(f"{path}:{number}: duplicate draft ID {draft_id!r}")
        seen.add(draft_id)
        drafts.append(row)
    return drafts


def load_labels(path: Path, drafts: list[dict]) -> list[Label]:
    draft_ids = {draft["id"] for draft in drafts}
    labels = []
    seen: set[tuple[str, str]] = set()
    with path.open(encoding="utf-8", newline="") as source:
        reader = csv.DictReader(source, delimiter="\t")
        if not {"draft_id", "term", "label"} <= set(reader.fieldnames or []):
            raise ValueError("label TSV requires draft_id, term, and label columns")
        for row in reader:
            draft_id, term, action = row["draft_id"], row["term"], row["label"]
            prefix = f"{path}:{reader.line_num}"
            if draft_id not in draft_ids:
                raise ValueError(f"{prefix}: unknown draft ID: {draft_id!r}")
            if term is None or not term.strip() or action is None:
                raise ValueError(f"{prefix}: missing term or label column")
            term = term.strip()
            key = (draft_id, term.casefold())
            if key in seen:
                raise ValueError(f"{prefix}: duplicate label for {draft_id!r}, {term!r}")
            seen.add(key)
            action = action.strip().casefold()
            if action in {"define", "skip"}:
                labels.append(Label(draft_id, term, action))
            elif action:
                raise ValueError(f"{prefix}: invalid gold label for {term!r}: {action!r}")
    return labels


def build_training_store(
    store: Path, drafts: list[dict], labels: list[Label], held_out: str,
    now: datetime, config: ReaderConfig,
) -> None:
    domains = {draft["id"]: draft.get("domain") or "general" for draft in drafts}
    cards: dict[tuple[str, str], dict] = {}
    actions: dict[tuple[str, str], str] = {}
    for label in labels:
        if label.draft_id == held_out:
            continue
        domain = domains[label.draft_id]
        key = (label.term.casefold(), domain)
        if key in actions and actions[key] != label.action:
            raise ValueError(f"conflicting training labels for {label.term!r} in {domain!r}")
        if key not in cards:
            actions[key] = label.action
            cards[key] = new_term(
                f"t_{len(cards) + 1:04d}", label.term, domain, author="imported",
                now=now, config=config,
            )
        record_evidence(
            cards[key],
            "labeled_known" if label.action == "skip" else "asked",
            source=f"gold:{label.draft_id}",
            time=now.isoformat(),
            config=config,
        )
    if not cards:
        raise ValueError(f"no training labels when holding out {held_out!r}")
    save_terms(store, list(cards.values()))
