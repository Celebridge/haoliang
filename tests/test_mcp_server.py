"""MCP server smoke test (skipped when mcp is not installed)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor

import pytest

pytest.importorskip("mcp")

from haoliang.jargon import JargonDecision
from haoliang.mcp_server import create_server
from haoliang.reader_tools import ReaderService
from haoliang.revision import RevisionResult


def test_create_server_registers_reader_tools(tmp_path):
    server = create_server(
        str(tmp_path / "reader"),
        allow_write=False,
        glossary_root=str(tmp_path / "glossary"),
    )

    assert server.name == "haoliang"
    tools = server._tool_manager._tools  # mcp 2.x internal registry
    assert "haoliang_brief" in tools
    assert "haoliang_domain_profile" in tools
    assert "haoliang_annotate" in tools
    assert "haoliang_pending_resolve" in tools


def test_mcp_annotation_hands_candidates_back_for_explicit_revision(tmp_path, monkeypatch):
    requests = []

    class LocalEditor:
        def revise(self, request):
            requests.append(request)
            return RevisionResult(text=request.draft)

    def unexpected_judge(_service):
        raise AssertionError("the default path must stay local")

    monkeypatch.setattr(ReaderService, "_jargon_judge", unexpected_judge)
    monkeypatch.setattr(ReaderService, "_revision_engine", lambda _: LocalEditor())
    server = create_server(str(tmp_path), allow_write=True)
    tools = server._tool_manager._tools
    annotate = tools["haoliang_annotate"]
    revise = tools["haoliang_revise"]
    assert "defer_unseen" in annotate.parameters["properties"]
    assert "selected_terms" in revise.parameters["properties"]
    assert "defer_unseen" not in annotate.parameters["required"]
    assert "selected_terms" not in revise.parameters["required"]
    text = "C1 会影响停顿。"

    default = annotate.fn(text=text, domain="jvm")
    assert default["undefined"] == []
    [candidate] = default["undecided"]
    assert candidate["term"] == "C1"
    assert "C1" in candidate["sentence"]
    assert annotate.fn(text=text, domain="jvm", defer_unseen=False)["undefined"] == ["C1"]
    # Old callers that explicitly requested recording retain the standalone policy.
    assert annotate.fn(text=text, domain="jvm", record_reviews=True)["undefined"] == ["C1"]
    assert revise.fn(text=text, domain="jvm", selected_terms=[])["undefined_before"] == []
    assert requests == []
    chosen = revise.fn(text=text, domain="jvm", selected_terms=["C1"])
    assert chosen["undefined_before"] == ["C1"]
    assert requests[0].undefined == ["C1"]
    assert not (tmp_path / "terms.jsonl").exists()


def test_mcp_explicit_judge_keeps_authorized_review_recording(tmp_path, monkeypatch):
    class ReviewJudge:
        def judge(self, draft, candidates, **kwargs):
            return [JargonDecision(term="C1", action="review", confidence=0.9)]

    monkeypatch.setattr(ReaderService, "_jargon_judge", lambda _: ReviewJudge())
    writable = create_server(str(tmp_path), allow_write=True)
    annotate = writable._tool_manager._tools["haoliang_annotate"].fn
    text = "C1 会影响停顿。"

    read_only = annotate(
        text=text, domain="jvm", judge=True, record_reviews=False, record_local_terms=False,
    )
    assert read_only["judge"]["used"]
    assert read_only["judge"]["reviews_written"] == 0
    assert not (tmp_path / "terms.jsonl").exists()

    written = annotate(text=text, domain="jvm", judge=True)
    assert written["undecided"] == []
    assert written["judge"]["reviews_written"] == 1
    term = json.loads((tmp_path / "terms.jsonl").read_text(encoding="utf-8"))
    assert term["term"] == "C1"
    assert term["pending_reviews"]


def test_activity_records_calls_without_logging_reader_content(tmp_path):
    store = tmp_path / "reader"
    glossary = str(tmp_path / "glossary")
    writable = create_server(str(store), allow_write=True, glossary_root=glossary)
    tools = writable._tool_manager._tools
    sensitive = "private-test-text"

    tools["haoliang_observe"].fn(
        term=sensitive, domain="test", kind="used", quote=sensitive, source=sensitive,
    )
    brief = tools["haoliang_brief"].fn(query=sensitive)
    [term] = brief["known"] + brief["uncertain"] + brief["unknown"]
    assert term["evidence"][0]["quote"] == sensitive
    assert term["evidence"][0]["source"] == sensitive
    tools["haoliang_annotate"].fn(text=sensitive, judge=False)
    with pytest.raises(ValueError):
        tools["haoliang_observe"].fn(term=sensitive, domain="test", kind=sensitive)

    read_only = create_server(str(store), glossary_root=glossary)
    with pytest.raises(PermissionError):
        read_only._tool_manager._tools["haoliang_propose"].fn(term=sensitive, domain="test")

    log = (store / "mcp-activity.jsonl").read_text(encoding="utf-8")
    entries = [json.loads(line) for line in log.splitlines()]
    starts = [entry for entry in entries if entry["event"] == "server_start"]
    assert [entry["write_enabled"] for entry in starts] == [True, False]
    calls = [entry for entry in entries if entry["event"] == "tool_call"]
    assert [(call["tool"], call["status"]) for call in calls] == [
        ("haoliang_observe", "ok"),
        ("haoliang_brief", "ok"),
        ("haoliang_annotate", "ok"),
        ("haoliang_observe", "error"),
        ("haoliang_propose", "denied"),
    ]
    assert calls[0]["evidence_written"] == 1
    assert calls[1]["matched_terms"] == 1
    assert calls[2]["reviews_written"] == calls[2]["local_terms_written"] == 0
    assert "evidence_written" not in calls[3]
    assert calls[3]["error_type"] == "ValueError"
    assert calls[4]["error_type"] == "PermissionError"
    assert all(call["duration_ms"] >= 0 for call in calls)
    assert sensitive not in log
    card = json.loads((store / "terms.jsonl").read_text(encoding="utf-8"))
    assert len(card["evidence"]) == 1


def test_observe_adds_context_to_existing_evidence_without_counting_it_twice(tmp_path):
    store = tmp_path / "reader"
    writable = create_server(str(store), allow_write=True)._tool_manager._tools
    observe = writable["haoliang_observe"]
    assert "context" in observe.parameters["properties"]
    assert "context" not in observe.parameters["required"]
    args = {
        "term": "分批部署",
        "domain": "交付",
        "kind": "corrected",
        "quote": "先让这一组跑一段时间。",
        "source": "fixture:rollout",
    }
    assert observe.fn(**args)["evidence_written"] == 1
    path = store / "terms.jsonl"
    before = json.loads(path.read_text())
    context = "正在把新版依次部署到三组机器。这一组是首批机器。"
    assert observe.fn(**args, context=context)["evidence_written"] == 0
    assert observe.fn(**args, context="另一个描述")["evidence_written"] == 0
    expected = before["evidence"][0] | {"context": context}
    assert json.loads(path.read_text()) == before | {"evidence": [expected]}

    readonly = create_server(str(store))._tool_manager._tools
    brief = readonly["haoliang_brief"].fn(query="分批部署", domain="交付")
    [item] = brief["known"] + brief["uncertain"] + brief["unknown"]
    assert item["evidence"] == [expected]
    log = (store / "mcp-activity.jsonl").read_text()
    counts = [e["evidence_written"] for e in map(json.loads, log.splitlines())
              if e.get("tool") == "haoliang_observe"]
    assert counts == [1, 0, 0]
    assert args["quote"] not in log
    assert context not in log


@pytest.mark.parametrize("field", ["quote", "source"])
def test_observe_requires_attribution_for_context(tmp_path, field):
    store = tmp_path / "reader"
    writable = create_server(str(store), allow_write=True)._tool_manager._tools
    args = {"term": "分批部署", "domain": "交付", "kind": "used",
            "quote": "先用分批部署。", "source": "fixture:rollout"}
    args[field] = " "
    with pytest.raises(ValueError, match="context requires a non-empty quote and source"):
        writable["haoliang_observe"].fn(**args, context="正在部署新版。")
    assert not (store / "terms.jsonl").exists()


def test_observe_deduplicates_concurrent_writes(tmp_path):
    args = {
        "term": "分批部署", "domain": "交付", "kind": "applied",
        "quote": "验证之后才继续。", "source": "fixture:rollout",
        "context": "已部署第一批机器，等待指标稳定。",
    }
    tools = [
        create_server(str(tmp_path), allow_write=True)._tool_manager._tools["haoliang_observe"]
        for _ in range(4)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda tool: tool.fn(**args), tools))
    assert sorted(result["evidence_written"] for result in results) == [0, 0, 0, 1]
    card = json.loads((tmp_path / "terms.jsonl").read_text())
    assert len(card["evidence"]) == 1
    assert card["evidence"][0]["context"] == args["context"]


def test_unavailable_activity_log_does_not_block_tools(tmp_path, caplog):
    store = tmp_path / "reader"
    (store / "mcp-activity.jsonl").mkdir(parents=True)
    server = create_server(str(store), allow_write=True, glossary_root=str(tmp_path / "glossary"))
    result = server._tool_manager._tools["haoliang_observe"].fn(
        term="GC", domain="jvm", kind="used",
    )
    assert result["evidence_count"] == 1
    assert caplog.text.count("Haoliang MCP activity log unavailable") == 1
