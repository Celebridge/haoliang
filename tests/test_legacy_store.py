import json
import sqlite3

import numpy as np
import pytest

from haoliang.embed import HashEmbedder, embed_cards
from haoliang.graph import build_edges, personalized_pagerank, shortest_path, write_edges
from haoliang.index import build_index, search_fts
from haoliang.query import query_store


@pytest.fixture
def store(tmp_path):
    cards = [
        {"id": "A", "title": "start", "question": "start"},
        {"id": "S", "title": "hidden", "question": "hidden", "sensitivity": "sensitive"},
        {"id": "B", "title": "end", "question": "end"},
        {"id": "K", "title": "skipped", "question": "skipped", "status": "skipped"},
    ]
    for card in cards:
        card.update(thread=card["id"], text=card["question"])
        card.setdefault("status", "answered")
        card.setdefault("sensitivity", "private")
    (tmp_path / "cards.jsonl").write_text("".join(json.dumps(c) + "\n" for c in cards))
    embed_cards(cards, HashEmbedder(), tmp_path)
    write_edges([
        {"src": a, "dst": b, "type": "related", "weight": 1}
        for a, b in [("A", "S"), ("S", "B"), ("A", "K")]
    ], tmp_path)
    build_index(tmp_path)
    return tmp_path


def test_filters_cover_graph_walk_explanations_and_fts(store):
    for mode in ("deep", "graph", "vector"):
        result = query_store(store, "start", mode=mode, explain=True)
        assert all(c["id"] in {"A", "B"} for c in result["cards"])
        assert all(set(c.get("path", [])) <= {"A", "B"} for c in result["cards"])
    opted_in = query_store(store, "start", mode="deep", include_sensitive=True)
    assert "S" in {c["id"] for c in opted_in["cards"]}
    assert search_fts(store, "hidden OR skipped") == []
    assert search_fts(store, "hidden", include_sensitive=True)[0]["id"] == "S"
    assert search_fts(store, "skipped", include_skipped=True)[0]["id"] == "K"


def test_graph_budgets(store):
    assert not query_store(store, "start", top_k=0, mode="deep")["cards"]
    res = query_store(store, "start", mode="deep", max_hops=0, include_sensitive=True)
    assert [card["id"] for card in res["cards"]] == [res["anchor"]]
    assert shortest_path([{"src": "A", "dst": "B"}], ["A"], "B", max_depth=0) is None


@pytest.mark.parametrize("mode", ["graph", "deep", "vector"])
def test_same_size_stale_embeddings_are_rejected(store, mode):
    path = store / "cards.jsonl"
    path.write_text(path.read_text().replace('"question": "start"', '"question": "changed"'))
    with pytest.raises(ValueError, match="rebuild"):
        query_store(store, "start", mode=mode)


def test_failed_index_rebuild_preserves_previous_searchable_index(store):
    path = store / "cards.jsonl"
    original = path.read_bytes()
    with path.open("a") as handle:
        handle.write('{"id":"A"}\n')
    with pytest.raises(sqlite3.IntegrityError):
        build_index(store)
    path.write_bytes(original)
    assert search_fts(store, "start")[0]["id"] == "A"


def test_sparse_pagerank_matches_dense_reference_and_preserves_directed_links():
    ids = ["A", "B", "C", "D"]
    cards = [{"id": a, "thread": a, "links": {"next": [b]}}
             for a, b in [("A", "B"), ("B", "A")]]
    links = build_edges(cards, np.eye(2), include_semantic=False)
    assert {(e["src"], e["dst"]) for e in links} == {("A", "B"), ("B", "A")}
    edges = links + [{"src": "B", "dst": "C", "weight": 0.5}]
    transition = np.array([[0, 1, 0, 0], [2/3, 0, 1/3, 0], [0, 1, 0, 0], [0, 0, 0, 0]])
    seed = np.array([0.8, 0, 0, 0.2])
    rank = seed.copy()
    for _ in range(40):
        rank = 0.85 * (transition.T @ rank) + 0.15 * seed
    np.testing.assert_allclose(
        personalized_pagerank(edges, ids, {"A": 4, "D": 1}), rank / rank.sum(), rtol=1e-6,
    )


def test_summary_rebuild_keeps_protected_vectors_off_the_remote_endpoint(store, tmp_path, monkeypatch):
    import haoliang.summarize as summarize_module
    from haoliang.embed import load_embeddings
    from haoliang.query import load_cards

    original, _ = load_embeddings(store)
    seen = []

    class Remote:
        name = "openai"
        model = "test"
        dim = original.shape[1]

        def embed(self, texts):
            seen.extend(texts)
            return np.zeros((len(texts), self.dim), dtype=np.float32)

    cards = load_cards(store)
    monkeypatch.setattr(summarize_module, "embedder_from_meta", lambda *a, **k: Remote())
    out = tmp_path / "rebuilt"
    summarize_module.rebuild_store(cards, store, out)
    assert "hidden" not in seen and "start" in seen
    rebuilt, meta = load_embeddings(out)
    np.testing.assert_array_equal(rebuilt[1], original[1])
    assert meta["ids"] == [card["id"] for card in cards]


def test_stale_fts_drops_hidden_and_deleted_cards_before_limit(store):
    from haoliang.jsonl_store import replace_jsonl
    from haoliang.query import load_cards

    cards = load_cards(store)
    cards[0]["sensitivity"] = "sensitive"
    replace_jsonl(store / "cards.jsonl", [card for card in cards if card["id"] != "B"])
    assert not search_fts(store, "start OR end")
    assert search_fts(store, "start", include_sensitive=True)[0]["id"] == "A"


def test_cloud_build_failure_preserves_existing_store(store, monkeypatch):
    from pathlib import Path

    from haoliang.cli import main

    class Remote:
        name = "openai"

        def embed(self, texts):
            pytest.fail("sensitive input was sent to the cloud backend")

    monkeypatch.setattr("haoliang.embed.make_embedder", lambda *a, **k: Remote())
    files = {f.name: f.read_bytes() for f in store.iterdir() if f.is_file()}
    fixtures = Path(__file__).parent / "fixtures"
    assert main(["build", "--source-md", str(fixtures/"source.md"), "--answers",
                 str(fixtures/"answers.json"), "--out", str(store), "--embedder", "openai"]) != 0
    assert files == {f.name: f.read_bytes() for f in store.iterdir() if f.is_file()}


def test_embedding_checksum_detects_mixed_generation_and_loads_legacy_meta(store):
    from haoliang.embed import load_embeddings

    matrix, meta = load_embeddings(store)
    np.save(store / "embeddings.npy", matrix[::-1])
    with pytest.raises(ValueError, match="checksum"):
        load_embeddings(store)
    meta.pop("matrix_digest")
    meta.pop("input_digest")
    (store / "embedding_meta.json").write_text(json.dumps(meta))
    assert load_embeddings(store)[0].shape == matrix.shape


def test_summary_omissions_and_malformed_lists_do_not_count_as_updates():
    from haoliang.summarize import summarize_cards

    class Summaries:
        batch_size = 8
        max_chars = 100

        def summarize_batch(self, cards):
            return {"A": {"summary": "Done"}, "B": {"claims": "one claim", "entities": "place"}}

    cards = [{"id": key, "text": "example"} for key in "ABC"]
    merged, stats = summarize_cards(cards, Summaries())
    assert stats["summarized"] == 1
    assert merged == [cards[0] | {"summary": "Done"}, cards[1], cards[2]]
