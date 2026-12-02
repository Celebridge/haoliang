"""ReaderService: long-lived primitives for MCP and harnesses."""

from __future__ import annotations

import os
from datetime import datetime, timezone

import pytest

from haoliang.concepts import new_concept, save_concepts
from haoliang.jargon import JargonDecision
from haoliang.reader_tools import ReaderService
from haoliang.revision import RevisionResult
from haoliang.term_store import load_terms, save_terms
from haoliang.terms import add_pending_review, new_term, record_evidence


def _seed(tmp_path):
    store = tmp_path / "reader"
    now = datetime.now(timezone.utc)
    safepoint = new_term(
        "t_0001",
        "safepoint",
        "jvm",
        aliases=["安全点"],
        now=now,
    )
    record_evidence(safepoint, "labeled_known", time=now.isoformat())
    gc = new_term("t_0002", "GC", "jvm", now=now)
    save_terms(store, [safepoint, gc])
    return store, now


def test_domain_profile_groups_terms(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store, allow_write=False)

    profile = service.domain_profile("jvm")

    assert [item["term"] for item in profile["known"]] == ["safepoint"]
    assert [item["term"] for item in profile["unknown"]] == ["GC"]
    assert profile["counts"]["terms"] == 2


def test_domain_profile_advice_uses_same_term_budget_as_buckets(tmp_path):
    save_terms(tmp_path, [new_term("t_0001", "GC", "jvm"), new_term("t_0002", "JIT", "jvm")])
    profile = ReaderService(tmp_path).domain_profile("jvm", max_terms=1)

    assert profile["counts"]["terms"] == 2
    assert [card["term"] for card in profile["unknown"]] == ["GC"]
    assert profile["advice"] == "先定义：GC"


def test_runtime_refresh_reads_replaced_ledger_with_same_mtime(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store)
    assert service.brief("GC")["coverage"]["terms"] == 1
    ledger = store / "terms.jsonl"
    metadata = ledger.stat()
    save_terms(store, [new_term("t_0001", "WAL", "db")])
    os.utime(ledger, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))

    assert service.brief("GC")["coverage"]["terms"] == 0
    assert service.brief("WAL")["coverage"]["terms"] == 1


def test_live_reads_share_updated_concept_labels(tmp_path):
    store, _ = _seed(tmp_path)
    concept_file = store / "concepts.jsonl"
    concept = new_concept("c_0001", "jvm-gc", "jvm", "旧标签", ["t_0002"])
    save_concepts(concept_file, [concept])
    service = ReaderService(store)
    assert service.brief("GC")["unknown"][0]["concepts"][0]["label"] == "旧标签"

    metadata = concept_file.stat()
    save_concepts(concept_file, [{**concept, "label": "新标签"}])
    os.utime(concept_file, ns=(metadata.st_atime_ns, metadata.st_mtime_ns))

    assert service.brief("GC")["unknown"][0]["concepts"][0]["label"] == "新标签"
    annotation = service.annotate("GC 会在这里停顿。")
    gc = next(item for item in annotation["candidates"] if item["text"] == "GC")
    assert gc["concepts"][0]["label"] == "新标签"


def test_brief_and_annotate(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store, allow_write=True, glossary_root=tmp_path / "glossary")

    brief = service.brief("GC 怎么调")
    result = service.annotate("GC 会在这里停顿。", domain="jvm")

    assert "GC" in [item["term"] for item in brief["unknown"]]
    assert "GC" in result["undefined"]


def test_write_guard(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store, allow_write=False)

    with pytest.raises(PermissionError):
        service.observe("GC", "jvm", "used")


def test_write_tools_refuse_sensitive_cards(tmp_path):
    hidden = new_term("t_0001", "隐私术语", "private", sensitivity="sensitive")
    add_pending_review(hidden, source="test", domain="private", reason="private note")
    save_terms(tmp_path, [hidden])
    service = ReaderService(tmp_path, allow_write=True, glossary_root=tmp_path / "glossary")

    for operation, args in (
        (service.propose, ("隐私术语", "private")),
        (service.observe, ("隐私术语", "private", "used")),
        (service.pending_resolve, ("t_0001", "archive")),
    ):
        with pytest.raises(PermissionError, match="unavailable"):
            operation(*args)

    assert service.pending_list() == []
    assert load_terms(tmp_path) == [hidden]


def test_writes_normalize_identity_before_card_lookup(tmp_path):
    service = ReaderService(tmp_path, allow_write=True, glossary_root=tmp_path / "glossary")

    original = service.propose("GC", "jvm")
    observed = service.observe(" GC ", " jvm ", "used")

    assert observed["id"] == original["id"]
    assert observed["evidence_count"] == 1
    assert len(load_terms(tmp_path)) == 1


def test_observe_and_pending_resolve(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store, allow_write=True, glossary_root=tmp_path / "glossary")

    observed = service.observe("GC", "jvm", "used", quote="用了 GC")
    assert observed["evidence_count"] == 1

    terms = load_terms(store)
    gc = next(item for item in terms if item["term"] == "GC")
    add_pending_review(
        gc,
        source="test",
        domain="jvm",
        reason="unsure",
        time="2026-11-19",
    )
    save_terms(store, terms)
    service.runtime.invalidate()

    assert service.pending_list()[0]["term"] == "GC"
    resolved = service.pending_resolve(gc["id"], "known", confirmed_by="user")
    assert resolved["pending_reviews"] == []
    assert resolved["status"] == "proposal"
    assert resolved["familiarity"]["id"] == "usable"
    assert any(
        event["kind"] == "self_report"
        for event in next(
            item for item in load_terms(store) if item["term"] == "GC"
        )["evidence"]
    )


class CountingJudge:
    def __init__(self):
        self.calls = 0
        self.last_usage: dict = {}

    def judge(self, text, contexts, **kwargs):
        self.calls += 1
        return [
            JargonDecision(term=item["term"], action="skip", confidence=0.9)
            for item in contexts
        ]


class RecordingReviser:
    def __init__(self):
        self.requests = []

    def revise(self, request):
        self.requests.append(request)
        return RevisionResult(text=request.draft)


def test_explicit_revision_selects_only_current_candidates_after_ledger_terms(tmp_path):
    reviser = RecordingReviser()
    service = ReaderService(tmp_path, allow_write=True, reviser=reviser)
    service.observe("GC", "jvm", "asked")
    text = "C1 和 C2 会影响 GC。"
    annotation = service.annotate(text, domain="jvm", defer_unseen=True)
    assert annotation["undefined"] == ["GC"]
    assert {"C1", "C2"} <= {item["term"] for item in annotation["undecided"]}

    empty = service.revise(text, domain="jvm", selected_terms=[])
    assert reviser.requests[-1].undefined == ["GC"]
    assert empty["undefined_before"] == ["GC"]
    selected = service.revise(
        text, domain="jvm", selected_terms=[" c2 ", "C2", "C1"], max_terms=2,
    )
    assert reviser.requests[-1].undefined == ["GC", "C2"]
    assert selected["undefined_before"] == ["GC", "C2", "C1"]


def test_explicit_revision_without_targets_skips_editor_and_legacy_keeps_behavior(tmp_path):
    reviser = RecordingReviser()
    service = ReaderService(tmp_path, reviser=reviser)
    text = "C1 会影响停顿。"
    assert service.revise(text, selected_terms=[])["undefined_before"] == []
    assert service.revise(text, selected_terms=["C1"], max_terms=0)["max_terms"] == 0
    assert reviser.requests == []
    assert service.revise(text)["undefined_before"] == ["C1"]
    assert reviser.requests[-1].undefined == ["C1"]


def test_explicit_revision_ignores_cached_judge_and_never_records(tmp_path):
    judge = CountingJudge()
    reviser = RecordingReviser()
    service = ReaderService(tmp_path, allow_write=True, judge=judge, reviser=reviser)
    text = "C1 会影响停顿。"
    assert service.annotate(text, judge=True)["undefined"] == []

    selected = service.revise(text, selected_terms=["C1"])

    assert selected["undefined_before"] == ["C1"]
    assert reviser.requests[-1].undefined == ["C1"]
    assert judge.calls == 1
    assert not (tmp_path / "terms.jsonl").exists()
    assert service.revise(text)["undefined_before"] == []
    assert judge.calls == 1


@pytest.mark.parametrize("options", [
    {"judge": True}, {"record_reviews": True}, {"record_local_terms": True},
])
def test_explicit_selection_and_deferred_annotation_reject_judge_and_writes(tmp_path, options):
    judge = CountingJudge()
    reviser = RecordingReviser()
    service = ReaderService(tmp_path, allow_write=True, judge=judge, reviser=reviser)
    text = "C1 会影响停顿。"
    with pytest.raises(ValueError, match="selected_terms requires"):
        service.revise(text, selected_terms=[], **options)
    with pytest.raises(ValueError, match="defer_unseen requires"):
        service.annotate(text, defer_unseen=True, **options)
    assert judge.calls == 0
    assert reviser.requests == []


def test_explicit_revision_rejects_absent_stale_and_hidden_terms(tmp_path):
    reviser = RecordingReviser()
    hidden = new_term("t_0001", "隐私术语", "jvm", sensitivity="sensitive")
    save_terms(tmp_path, [hidden])
    service = ReaderService(tmp_path, allow_write=True, reviser=reviser)
    text = "C1 和隐私术语都会出现。"
    annotation = service.annotate(text, domain="jvm", defer_unseen=True)
    assert "C1" in {item["term"] for item in annotation["undecided"]}
    service.observe("C1", "jvm", "asked")

    for term in ("任意词", "隐私术语", "C1"):
        with pytest.raises(ValueError, match="not an undecided candidate"):
            service.revise(text, domain="jvm", selected_terms=[term], max_terms=0)
    assert reviser.requests == []


def test_annotation_cache_reuses_judge_for_same_text(tmp_path):
    store, _ = _seed(tmp_path)
    judge = CountingJudge()
    service = ReaderService(store, allow_write=True, judge=judge)

    first = service.annotate("C1 会影响停顿。", domain="jvm", judge=True)
    second = service.annotate("C1 会影响停顿。", domain="jvm", judge=True)
    revised = service.revise("C1 会影响停顿。", domain="jvm", judge=True)

    assert judge.calls == 1
    assert first["candidates"] == second["candidates"]
    assert first["judge"] == second["judge"]
    assert revised["undefined_before"] == []


def test_annotation_cache_keeps_project_keys_separate(tmp_path):
    judge = CountingJudge()
    service = ReaderService(tmp_path, judge=judge)
    draft = "C1 会影响停顿。"

    for project in ("project-a", "project-b", "project-a", "project-b"):
        service.annotate(draft, domain="jvm", project=project, judge=True)

    assert judge.calls == 2


def test_revision_reports_judge_fallback(tmp_path):
    class UnavailableJudge:
        def judge(self, *args, **kwargs):
            raise RuntimeError("provider unavailable")

    service = ReaderService(tmp_path, judge=UnavailableJudge())
    result = service.revise("C1 会影响停顿。", judge=True, max_terms=0)

    assert result["judge_error"] == "provider unavailable"
    assert "C1" in result["undefined_before"]


def test_annotation_cache_clears_after_write(tmp_path):
    store, _ = _seed(tmp_path)
    judge = CountingJudge()
    service = ReaderService(store, allow_write=True, judge=judge)

    service.annotate("C1 会影响停顿。", domain="jvm", judge=True)
    service.observe("GC", "jvm", "used")
    service.annotate("C1 会影响停顿。", domain="jvm", judge=True)

    assert judge.calls == 2


def test_brief_empty_is_explicit_about_coverage(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store, allow_write=False)

    brief = service.brief("Kafka 的 ISR 是什么", domain="jvm")

    assert brief["known"] == []
    assert brief["uncertain"] == []
    assert brief["unknown"] == []
    assert "不要据此推断读者水平" in brief["advice"]
    assert brief["coverage"]["domain_terms"] >= 1


def test_global_brief_does_not_include_domain_prior(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store)
    result = service.brief("GC", domain="jvm", domain_mode="global")
    without_domain = service.brief("GC", domain_mode="global")

    assert result["domain_profile"] is None
    assert result["coverage"] == without_domain["coverage"]
    assert result["unknown"] == without_domain["unknown"]


def test_brief_excludes_unrelated_domain_fallback(tmp_path):
    store, _ = _seed(tmp_path)
    terms = load_terms(store)
    terms.append(new_term("t_0003", "C1", "jvm", now=datetime(2026, 11, 19, tzinfo=timezone.utc)))
    save_terms(store, terms)
    service = ReaderService(store, allow_write=False)

    brief = service.brief("safepoint 是什么", domain="jvm")

    assert [item["term"] for item in brief["known"]] == ["safepoint"]
    assert "C1" not in [item["term"] for item in brief["unknown"]]
    assert "C1" not in brief["advice"]


def test_revise_reports_undefined_after(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store, allow_write=True)

    class FakeReviser:
        def revise(self, request):
            return RevisionResult(
                text=request.draft.replace("C1", "C1（客户端即时编译器）", 1),
                notes="test",
            )

    service._reviser = FakeReviser()
    result = service.revise("C1 会影响停顿。", domain="jvm")

    assert result["undefined_before"] == ["C1"]
    assert result["undefined_after"] == []
    assert result["final"].startswith("C1（客户端即时编译器）")


def test_revise_notes_list_uncovered_terms(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store, allow_write=True)

    result = service.revise("C1 会影响停顿。", domain="jvm", max_terms=0)

    assert result["undefined_after"] == ["C1"]
    assert "未覆盖" in result["notes"]
    assert "C1" in result["notes"]


def test_annotation_cache_clears_after_external_write(tmp_path):
    store, _ = _seed(tmp_path)
    judge = CountingJudge()
    service = ReaderService(store, allow_write=True, judge=judge)

    service.annotate("C1 会影响停顿。", domain="jvm", judge=True)
    terms = load_terms(store)
    terms.append(
        new_term("t_0090", "C1", "jvm", now=datetime(2026, 11, 20, tzinfo=timezone.utc))
    )
    save_terms(store, terms)

    service.annotate("C1 会影响停顿。", domain="jvm", judge=True)

    assert judge.calls == 2


def test_pending_archive_does_not_require_user_confirmation(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store, allow_write=True)
    terms = load_terms(store)
    gc = next(item for item in terms if item["term"] == "GC")
    add_pending_review(
        gc,
        source="test",
        domain="jvm",
        reason="unsure",
        time="2026-11-20",
    )
    save_terms(store, terms)
    service.runtime.invalidate()

    result = service.pending_resolve(gc["id"], "archive")

    assert result["status"] == "archived"
    assert result["pending_reviews"] == []


def test_propose_creates_a_card_in_the_requested_domain(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store, allow_write=True)

    service.propose("节点", "k8s")
    service.propose("节点", "db")

    domains = [
        item["domain"]
        for item in load_terms(store)
        if item["term"] == "节点"
    ]
    assert set(domains) == {"k8s", "db"}


def test_agent_cannot_certify_pending_known(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store, allow_write=True)

    with pytest.raises(ValueError):
        service.pending_resolve("t_0002", "known")


def test_local_glossary_blocks_observe(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store, allow_write=True, glossary_root=tmp_path / "glossary")

    service.glossary_add(
        "Aether",
        "project",
        "demo",
        definition="失败补偿层",
    )

    with pytest.raises(ValueError):
        service.observe("Aether", "demo", "asked")


def test_propose_creates_proposal(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store, allow_write=True)

    result = service.propose("ZGC", "jvm")

    assert result["status"] == "proposal"
    assert result["term"] == "ZGC"


def test_revise_without_undefined_does_not_call_editor(tmp_path):
    store, _ = _seed(tmp_path)
    service = ReaderService(store, allow_write=True)

    result = service.revise("safepoint 是安全点。", domain="jvm")

    assert result["final"] == "safepoint 是安全点。"
    assert result["notes"] == "nothing to revise"
