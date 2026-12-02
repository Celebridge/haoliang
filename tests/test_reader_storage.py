from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from haoliang.concepts import edit_concepts, load_concepts, new_concept
from haoliang.glossary import glossary_path, load_local_terms, new_local_term, save_local_terms
from haoliang.reader_tools import ReaderService
from haoliang.term_store import edit_terms, load_terms
from haoliang.terms import new_term, record_observation


def test_unicode_separators_round_trip_in_all_reader_ledgers(tmp_path):
    content = "前半段\u2028后半段\u2029下一步"
    with edit_terms(tmp_path) as terms:
        card = new_term("t_0001", "分批部署", "工程实践")
        record_observation(card, "used", quote=content, source="fixture", context=content)
        terms.append(card)
    assert load_terms(tmp_path)[0]["evidence"][0]["context"] == content

    path = tmp_path / "concepts.jsonl"
    with edit_concepts(path) as concepts:
        concepts.append(new_concept("c_0001", "部署", "工程实践", "部署", ["t_0001"], summary=content))
    assert load_concepts(path)[0]["summary"] == content

    service = ReaderService(tmp_path, allow_write=True, glossary_root=tmp_path)
    service.glossary_add("Aether", "project", "demo", definition=content)
    assert service.glossary_list("demo")[0]["definition"] == content


def test_concurrent_glossary_writers_allocate_unique_ids(tmp_path):
    count = 8
    barrier = Barrier(count)

    def write(index):
        service = ReaderService(tmp_path, allow_write=True, glossary_root=tmp_path)
        barrier.wait(timeout=10)
        return service.glossary_add(f"word {index}", "project", "demo")["id"]

    with ThreadPoolExecutor(max_workers=count) as executor:
        ids = set(executor.map(write, range(count)))
    assert len(ids) == count
    assert {item["id"] for item in load_local_terms(glossary_path("demo", tmp_path))} == ids


def test_glossary_list_distinguishes_projects_sharing_a_file(tmp_path):
    service = ReaderService(tmp_path, allow_write=True, glossary_root=tmp_path)
    service.glossary_add("alpha", "project", "a/b")
    service.glossary_add("beta", "project", "a_b")
    assert [item["term"] for item in service.glossary_list("a/b")] == ["alpha"]
    assert [item["term"] for item in service.glossary_list("a_b")] == ["beta"]


def test_glossary_update_does_not_return_sensitive_definition(tmp_path):
    path = glossary_path("demo", tmp_path)
    original = new_local_term(
        "g_0001", "Aether", "project", "demo", definition="fixture", sensitivity="sensitive"
    )
    save_local_terms(path, [original])
    service = ReaderService(tmp_path, allow_write=True, glossary_root=tmp_path)
    with pytest.raises(PermissionError, match="sensitive glossary entry"):
        service.glossary_add("Aether", "project", "demo")
    assert load_local_terms(path) == [original]


def test_transaction_rejects_invalid_new_term_before_persisting(tmp_path):
    with (
        pytest.raises(ValueError, match="canon term must have at least one evidence item"),
        edit_terms(tmp_path) as terms,
    ):
        card = new_term("t_0001", "分批部署", "工程实践")
        card["status"] = "canon"
        terms.append(card)
    assert load_terms(tmp_path) == []
