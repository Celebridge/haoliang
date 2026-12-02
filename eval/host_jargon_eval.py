"""Export draft-only host review tasks and score a leave-one-draft-out replay."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from host_eval_data import (
    GOLD_TIME,
    build_training_store,
    evaluation_time,
    load_drafts,
    load_labels,
)

from haoliang.annotate import annotate
from haoliang.reader_config import load_config
from haoliang.revision import revision_targets

VERSION = 1
ACTIONS = frozenset({"define", "skip", "undecided"})


@dataclass(frozen=True)
class Fold:
    draft: dict
    labels: dict[str, str]
    legacy: tuple[str, ...]
    deferred: tuple[str, ...]


def prepare_folds(
    drafts_path: Path, labels_path: Path, now: datetime, config_path: Path | None = None
) -> list[Fold]:
    drafts = load_drafts(drafts_path)
    labels = load_labels(labels_path, drafts)
    if len(drafts) < 2:
        raise ValueError("leave-one-draft-out replay requires at least two drafts")
    labels_by_draft: dict[str, dict[str, str]] = {draft["id"]: {} for draft in drafts}
    for label in labels:
        labels_by_draft[label.draft_id][label.term.casefold()] = label.action
    if not labels:
        raise ValueError("gold replay requires labeled terms")

    config = load_config(config_path)
    folds: list[Fold] = []
    with tempfile.TemporaryDirectory(prefix="haoliang-host-jargon-") as temporary:
        for index, draft in enumerate(drafts):
            draft_id = draft["id"]
            store = Path(temporary) / str(index)
            build_training_store(store, drafts, labels, draft_id, now, config)

            domain = draft.get("domain")
            text = draft["text"]
            options = {"domain": domain, "now": now, "config": config}
            legacy = annotate(store, text, **options)
            deferred = annotate(store, text, defer_unseen=True, **options)
            host_draft = {
                "id": draft_id,
                "domain": domain,
                "text": text,
                "candidates": [
                    {"term": row["term"], "sentence": row["sentence"]}
                    for row in deferred["undecided"]
                ],
            }
            folds.append(
                Fold(
                    draft=host_draft,
                    labels=labels_by_draft[draft_id],
                    legacy=tuple(legacy["undefined"]),
                    deferred=tuple(deferred["undefined"]),
                )
            )
    return folds


def host_input(folds: list[Fold]) -> dict:
    return {"version": VERSION, "drafts": [fold.draft for fold in folds]}


def validate_host_decisions(data: object, folds: list[Fold]) -> dict[str, dict[str, str]]:
    if (
        not isinstance(data, dict)
        or type(data.get("version")) is not int
        or data["version"] != VERSION
        or not isinstance(data.get("drafts"), list)
    ):
        raise ValueError("host decisions require version=1 and a drafts list")

    allowed = {
        fold.draft["id"]: {row["term"] for row in fold.draft["candidates"]}
        for fold in folds
    }
    result: dict[str, dict[str, str]] = {}
    for draft in data["drafts"]:
        if not isinstance(draft, dict) or not isinstance(draft.get("id"), str):
            raise TypeError("each response draft requires a string id")
        draft_id = draft["id"]
        if draft_id not in allowed:
            raise ValueError(f"unknown draft ID: {draft_id!r}")
        if draft_id in result:
            raise ValueError(f"duplicate draft ID: {draft_id!r}")
        if not isinstance(draft.get("decisions"), list):
            raise TypeError(f"{draft_id!r}: decisions must be a list")

        decisions: dict[str, str] = {}
        for row in draft["decisions"]:
            if not isinstance(row, dict):
                raise TypeError(f"{draft_id!r}: each decision must be an object")
            term, action = row.get("term"), row.get("action")
            if not isinstance(term, str) or term not in allowed[draft_id]:
                raise ValueError(f"{draft_id!r}: term was not offered to the host: {term!r}")
            if not isinstance(action, str) or action not in ACTIONS:
                raise ValueError(f"{draft_id!r}, {term!r}: invalid action {action!r}")
            key = term.casefold()
            if key in decisions:
                raise ValueError(f"{draft_id!r}: duplicate decision for {term!r}")
            decisions[key] = action
        result[draft_id] = decisions

    missing = sorted(allowed.keys() - result.keys())
    if missing:
        raise ValueError("missing draft IDs: " + ", ".join(missing))
    return result


def _record(counts: Counter, label: str, action: str) -> None:
    counts["labeled"] += 1
    if action == "undecided":
        counts[f"undecided_{label}"] += 1
    elif label == "define":
        counts["tp" if action == "define" else "fn"] += 1
    else:
        counts["fp" if action == "define" else "tn"] += 1


def _metrics(counts: Counter) -> dict:
    pending = counts["undecided_define"] + counts["undecided_skip"]
    total = counts["labeled"]
    return {
        "labeled": total,
        "correct_explanations": counts["tp"],
        "extra_explanations": counts["fp"],
        "missing_explanations": counts["fn"],
        "correct_skips": counts["tn"],
        "undecided": pending,
        "undecided_need_explanation": counts["undecided_define"],
        "undecided_can_skip": counts["undecided_skip"],
        "needed_but_not_selected": counts["fn"] + counts["undecided_define"],
        "coverage": (total - pending) / total if total else None,
    }


def _host_metrics(counts: Counter) -> dict:
    total = sum(counts.values())
    return {
        "offered_labeled": total,
        "define": counts["define"],
        "skip": counts["skip"],
        "undecided": counts["undecided"],
        "omitted": counts["omitted"],
        "coverage": (counts["define"] + counts["skip"]) / total if total else None,
    }


BUDGET_METRICS = (
    "selected_slots",
    "selected_unlabeled",
    "correct_explanations",
    "extra_explanations",
    "needed_but_not_selected",
)


def _budget_counts(targets: list[str], labels: dict[str, str]) -> Counter:
    selected = {term.casefold() for term in targets}
    return Counter(
        selected_slots=len(targets),
        selected_unlabeled=sum(key not in labels for key in selected),
        correct_explanations=sum(labels.get(key) == "define" for key in selected),
        extra_explanations=sum(labels.get(key) == "skip" for key in selected),
        needed_but_not_selected=sum(
            label == "define" and key not in selected for key, label in labels.items()
        ),
    )


def _budget_metrics(counts: Counter) -> dict:
    return {name: counts[name] for name in BUDGET_METRICS}


def evaluate(
    folds: list[Fold], decisions_by_draft: dict[str, dict[str, str]], *, max_terms: int | None = None
) -> dict:
    budget = max(0, load_config().revision.max_terms if max_terms is None else max_terms)
    legacy_all: Counter = Counter()
    host_all: Counter = Counter()
    decision_all: Counter = Counter()
    budget_legacy_all: Counter = Counter()
    budget_host_all: Counter = Counter()
    by_draft = []
    for fold in folds:
        draft_id = fold.draft["id"]
        decisions = decisions_by_draft[draft_id]
        candidates = fold.draft["candidates"]
        offered = {item["term"].casefold(): item["term"] for item in candidates}
        legacy_keys = {term.casefold() for term in fold.legacy}
        deferred_keys = {term.casefold() for term in fold.deferred}
        legacy: Counter = Counter()
        host: Counter = Counter()
        host_decisions: Counter = Counter()
        for key, label in fold.labels.items():
            _record(legacy, label, "define" if key in legacy_keys else "skip")
            if key in offered:
                action = decisions.get(key, "omitted")
                host_decisions[action] += 1
                if action == "omitted":
                    action = "undecided"
            else:
                action = "define" if key in deferred_keys else "skip"
            _record(host, label, action)

        selected = [offered[key] for key, action in decisions.items() if action == "define"]
        legacy_targets = revision_targets({"undefined": fold.legacy})[:budget]
        host_targets = revision_targets(
            {"undefined": fold.deferred, "undecided": candidates}, selected
        )[:budget]
        legacy_budget = _budget_counts(legacy_targets, fold.labels)
        host_budget = _budget_counts(host_targets, fold.labels)
        legacy_all.update(legacy)
        host_all.update(host)
        decision_all.update(host_decisions)
        budget_legacy_all.update(legacy_budget)
        budget_host_all.update(host_budget)
        by_draft.append({
            "id": draft_id,
            "local_legacy": _metrics(legacy),
            "B": _metrics(host),
            "host_decisions": _host_metrics(host_decisions),
            "editor_budget": {
                "local_legacy": _budget_metrics(legacy_budget),
                "B": _budget_metrics(host_budget),
            },
        })

    return {
        "version": VERSION,
        "context": "draft_and_domain_only",
        "folds": len(folds),
        "local_legacy": _metrics(legacy_all),
        "B": _metrics(host_all),
        "host_decisions": _host_metrics(decision_all),
        "editor_budget": {
            "max_terms_per_draft": budget,
            "local_legacy": _budget_metrics(budget_legacy_all),
            "B": _budget_metrics(budget_host_all),
        },
        "by_draft": by_draft,
    }


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_json(path: Path) -> object:
    def unique_keys(pairs: list[tuple[str, object]]) -> dict:
        fields: dict = {}
        for key, value in pairs:
            if key in fields:
                raise ValueError(f"duplicate JSON field: {key!r}")
            fields[key] = value
        return fields

    return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys)


def _print_summary(report: dict) -> None:
    print(f"folds={report['folds']}  context=draft_and_domain_only  scored=labeled_only")
    print(f"{'metric':<28}  {'local legacy':>12}  {'B + host':>12}")
    names = (
        "labeled",
        "correct_explanations",
        "extra_explanations",
        "missing_explanations",
        "correct_skips",
        "undecided",
        "undecided_need_explanation",
        "undecided_can_skip",
        "needed_but_not_selected",
        "coverage",
    )
    for name in names:
        legacy, host = (report[arm][name] for arm in ("local_legacy", "B"))
        if name == "coverage":
            print(f"{name:<28}  {legacy:>12.1%}  {host:>12.1%}")
        else:
            print(f"{name:<28}  {legacy:>12}  {host:>12}")
    counts = report["host_decisions"]
    print("Host responses on offered labeled terms")
    print(
        f"offered={counts['offered_labeled']}  define={counts['define']}  skip={counts['skip']}  "
        f"undecided={counts['undecided']}  omitted={counts['omitted']}"
    )
    if counts["coverage"] is not None:
        print(f"host_coverage={counts['coverage']:.1%}")

    budget = report["editor_budget"]
    print(f"Editor budget: max_terms_per_draft={budget['max_terms_per_draft']}")
    print(f"{'metric':<28}  {'local legacy':>12}  {'B + host':>12}")
    for name in BUDGET_METRICS:
        legacy, host = (budget[arm][name] for arm in ("local_legacy", "B"))
        print(f"{name:<28}  {legacy:>12}  {host:>12}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="host-jargon-eval")
    commands = parser.add_subparsers(dest="command", required=True)
    export = commands.add_parser("export", help="write draft-only inputs for the host")
    score = commands.add_parser("score", help="score returned host decisions")
    for command in (export, score):
        command.add_argument("--drafts", type=Path, required=True, help="user-supplied draft JSONL")
        command.add_argument("--labels", type=Path, required=True, help="user-supplied label TSV")
        command.add_argument("--config", type=Path)
        command.add_argument("--now", type=evaluation_time, default=GOLD_TIME)
    export.add_argument("--out", type=Path, required=True)
    score.add_argument("--input", type=Path, help="verify an earlier export matches regenerated input")
    score.add_argument("--decisions", type=Path, required=True)
    score.add_argument("--max-terms", type=int, help="override the per-draft editor budget")
    score.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.command == "score" and args.max_terms is not None and args.max_terms < 0:
        parser.error("--max-terms must be >= 0")

    try:
        folds = prepare_folds(args.drafts, args.labels, args.now, args.config)
        exported = host_input(folds)
        if args.command == "export":
            _write_json(args.out, exported)
            print(f"wrote {len(folds)} draft-only folds to {args.out}")
            return 0
        if args.input is not None and _read_json(args.input) != exported:
            raise ValueError("input differs from the regenerated fold export")
        decisions = validate_host_decisions(_read_json(args.decisions), folds)
        budget = args.max_terms
        if budget is None:
            budget = load_config(args.config).revision.max_terms
        report = evaluate(folds, decisions, max_terms=budget)
        report["evaluation_time"] = args.now.isoformat()
        _print_summary(report)
        if args.out is not None:
            _write_json(args.out, report)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
