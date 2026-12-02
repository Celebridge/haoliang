import json

from haoliang.cli import main
from haoliang.term_store import save_terms
from haoliang.terms import new_term, record_evidence


def _seed_store(store):
    card = new_term("t_0001", "safepoint", "jvm")
    record_evidence(card, "used", quote="Old example.", time="2026-11-01")
    record_evidence(card, "used", quote="Legacy example.", time="2026-11-02")
    record_evidence(
        card,
        "applied",
        quote="I checked that pause.\nIt began at a safepoint.",
        context="Investigating a JVM pause.",
        source="fixture:cli-evidence",
        time="2026-11-03",
    )
    card["evidence"].append({"kind": "labeled_known", "weight": 0.8, "time": "2026-11-04"})
    hidden = new_term("t_0002", "safepoint", "private", sensitivity="sensitive")
    record_evidence(hidden, "used", quote="Hidden example.")
    save_terms(store, [card, hidden])


def test_slice_text_shows_all_visible_evidence(tmp_path, capsys):
    _seed_store(tmp_path)

    assert main(["slice", "safepoint", "--store", str(tmp_path)]) == 0

    output = capsys.readouterr().out
    assert 'applied · 2026-11-03T00:00:00+00:00 · "fixture:cli-evidence"' in output
    assert r'原话 "I checked that pause.\nIt began at a safepoint."' in output
    assert '场景 "Investigating a JVM pause."' in output
    assert 'used · 2026-11-02T00:00:00+00:00  原话 "Legacy example."' in output
    assert output.count("场景") == 1
    assert "Old example." in output
    assert "labeled_known · 2026-11-04  权重 0.8" in output
    assert "Hidden example." not in output


def test_draft_evidence_only_appears_in_text_output(tmp_path, capsys):
    store = tmp_path / "reader"
    trace = tmp_path / "usage.jsonl"
    _seed_store(store)
    args = [
        "draft", "safepoint", "--draft", "Explaining a JVM detail.",
        "--store", str(store), "--trace", str(trace), "--no-revise",
    ]

    assert main(args) == 0
    output = capsys.readouterr().out
    assert "I checked that pause." in output
    assert "Investigating a JVM pause." in output

    assert main([*args, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    records = trace.read_text(encoding="utf-8").splitlines()
    assert [json.loads(record) for record in records] == [payload, payload]
    for record in records:
        assert "I checked that pause." not in record
        assert "Investigating a JVM pause." not in record


def test_cli_host_choice_empty_and_selected(tmp_path, capsys, monkeypatch):
    from haoliang.revision import RevisionResult

    calls = []

    class Editor:
        def __init__(self, *, rules):
            pass

        def revise(self, request):
            calls.append(request.undefined)
            return RevisionResult(text=request.draft)

    monkeypatch.setattr("haoliang.cli.LLMReviser", Editor)
    args = ["C1 会影响停顿。", "--domain", "jvm", "--store", str(tmp_path), "--json"]
    assert main(["annotate", *args, "--defer-unseen"]) == 0
    annotated = json.loads(capsys.readouterr().out)
    assert annotated["undefined"] == []
    assert "C1" in [entry["term"] for entry in annotated["undecided"]]
    assert main(["revise", *args, "--selected-terms"]) == 0
    assert json.loads(capsys.readouterr().out)["undefined"] == []
    assert not calls
    assert main(["revise", *args, "--selected-terms", "c1", "C1"]) == 0
    assert json.loads(capsys.readouterr().out)["undefined"] == ["C1"]
    assert calls == [["C1"]]
    assert main(["revise", *args, "--selected-terms", "不存在的词"]) != 0
    assert calls == [["C1"]]
    assert not (tmp_path / "terms.jsonl").exists()
