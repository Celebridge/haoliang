"""Fold isolation and host decision scoring for the draft-only replay."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def host_eval(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "eval"))
    return importlib.import_module("host_jargon_eval")


def test_export_includes_only_draft_and_heldout_candidates(host_eval, tmp_path):
    rows = [
        {"id": "one", "text": "GC 会停顿。", "domain": "jvm"},
        {"id": "two", "text": "JIT 会编译。", "domain": "jvm"},
    ]
    drafts = tmp_path / "drafts.jsonl"
    labels = tmp_path / "labels.tsv"
    drafts.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    labels.write_text(
        "draft_id\tterm\tlabel\tnote\none\tGC\tdefine\tprivate note\n"
        "two\tJIT\tskip\t\n",
        encoding="utf-8",
    )
    now = host_eval.evaluation_time(host_eval.GOLD_TIME)
    folds = host_eval.prepare_folds(drafts, labels, now)
    exported = host_eval.host_input(folds)

    assert exported == host_eval.host_input(host_eval.prepare_folds(drafts, labels, now))
    assert exported == {
        "version": 1,
        "drafts": [
            {**rows[0], "candidates": [{"term": "GC", "sentence": "GC 会停顿。"}]},
            {**rows[1], "candidates": [{"term": "JIT", "sentence": "JIT 会编译。"}]},
        ],
    }


def test_scoring_distinguishes_skip_review_and_omission(host_eval):
    fold = host_eval.Fold(
        draft={
            "id": "one",
            "candidates": [
                {"term": term} for term in ("C1", "C2", "C3", "C4", "C5", "unlabeled")
            ],
        },
        labels={
            "gc": "define",
            "c1": "define",
            "c2": "skip",
            "c3": "define",
            "c4": "skip",
            "c5": "define",
        },
        legacy=("GC", "C1", "C2", "C3", "C4", "C5"),
        deferred=("GC",),
    )
    decisions = host_eval.validate_host_decisions(
        {
            "version": 1,
            "drafts": [
                {
                    "id": "one",
                    "decisions": [
                        {"term": "C2", "action": "skip"},
                        {"term": "C3", "action": "undecided"},
                        {"term": "C4", "action": "define"},
                        {"term": "C5", "action": "skip"},
                        {"term": "unlabeled", "action": "define"},
                    ],
                }
            ],
        },
        [fold],
    )
    report = host_eval.evaluate([fold], decisions)

    assert report["local_legacy"]["extra_explanations"] == 2
    assert report["B"] == {
        "labeled": 6,
        "correct_explanations": 1,
        "extra_explanations": 1,
        "missing_explanations": 1,
        "correct_skips": 1,
        "undecided": 2,
        "undecided_need_explanation": 2,
        "undecided_can_skip": 0,
        "needed_but_not_selected": 3,
        "coverage": 4 / 6,
    }
    assert report["host_decisions"] == {
        "offered_labeled": 5,
        "define": 1,
        "skip": 2,
        "undecided": 1,
        "omitted": 1,
        "coverage": 3 / 5,
    }


def test_editor_budget_uses_service_order_and_counts_unlabeled_slots(host_eval):
    fold = host_eval.Fold(
        draft={
            "id": "one",
            "candidates": [{"term": term} for term in ("NoLabel", "Need", "Extra")],
        },
        labels={"evidence": "define", "need": "define", "extra": "skip"},
        legacy=("Evidence", "NoLabel", "Need", "Extra"),
        deferred=("Evidence",),
    )
    # B uses the host's order: Extra, NoLabel, Need. Evidence comes before them.
    decisions = {"one": {"extra": "define", "nolabel": "define", "need": "define"}}
    report = host_eval.evaluate([fold], decisions, max_terms=3)

    assert report["local_legacy"]["extra_explanations"] == 1
    assert report["B"]["extra_explanations"] == 1
    assert report["editor_budget"] == {
        "max_terms_per_draft": 3,
        "local_legacy": {
            "selected_slots": 3,
            "selected_unlabeled": 1,
            "correct_explanations": 2,
            "extra_explanations": 0,
            "needed_but_not_selected": 0,
        },
        "B": {
            "selected_slots": 3,
            "selected_unlabeled": 1,
            "correct_explanations": 1,
            "extra_explanations": 1,
            "needed_but_not_selected": 1,
        },
    }
    limit = host_eval.evaluate([fold], decisions, max_terms=1)["editor_budget"]
    assert limit["B"]["correct_explanations"] == 1
    assert limit["B"]["extra_explanations"] == 0


@pytest.mark.parametrize(
    ("drafts", "error"),
    [
        ([{"id": "other", "decisions": []}], "unknown draft ID"),
        ([{"id": "one", "decisions": []}] * 2, "duplicate draft ID"),
        ([{"id": "one", "decisions": [{"term": "made-up", "action": "skip"}]}],
         "not offered to the host"),
        ([{"id": "one", "decisions": [{"term": "GC", "action": "skip"}] * 2}],
         "duplicate decision"),
        ([{"id": "one", "decisions": [{"term": "GC", "action": "assume"}]}], "invalid action"),
        ([], "missing draft IDs"),
    ],
)
def test_host_rejects_wrong_drafts_and_invented_decisions(host_eval, drafts, error):
    fold = host_eval.Fold(
        draft={"id": "one", "candidates": [{"term": "GC"}]},
        labels={},
        legacy=(),
        deferred=(),
    )
    with pytest.raises(ValueError, match=error):
        host_eval.validate_host_decisions({"version": 1, "drafts": drafts}, [fold])
