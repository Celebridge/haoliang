"""Provider request behavior without a live SDK or credentials."""

from __future__ import annotations

import sys
from types import SimpleNamespace

import pytest

from haoliang.edges_llm import EdgeExtractor
from haoliang.llm import LLMSettings, OpenAICompatibleClient
from haoliang.summarize import Summarizer


@pytest.fixture
def fake_sdk(monkeypatch):
    calls = []
    message = SimpleNamespace(content='{"items":[],"edges":[]}')

    def create(**params):
        calls.append(params)
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setitem(sys.modules, "openai", SimpleNamespace(OpenAI=lambda **params: sdk))
    monkeypatch.setenv("DEEPSEEK_API_KEY", "synthetic-test-key")
    return calls, message


@pytest.mark.parametrize(
    ("endpoint", "configured_model", "sent_model", "thinking"),
    [
        ("https://api.deepseek.com", "deepseek-flash", "deepseek-flash", "disabled"),
        ("https://api.deepseek.com/v1", "deepseek-chat", "deepseek-flash", "disabled"),
        ("https://api.deepseek.com", "deepseek-reasoner", "deepseek-flash", "enabled"),
        ("https://api.deepseek.com", "deepseek-v4-pro", "deepseek-v4-pro", None),
        ("https://proxy.test/v1", "deepseek-chat", "deepseek-chat", None),
        ("https://api.deepseek.com.proxy.test", "deepseek-flash", "deepseek-flash", None),
    ],
)
def test_chat_request_preserves_provider_specific_thinking(
    fake_sdk, endpoint, configured_model, sent_model, thinking
):
    calls, _ = fake_sdk
    client = OpenAICompatibleClient(LLMSettings(model=configured_model, base_url=endpoint))

    client.complete(
        [{"role": "user", "content": "hello"}],
        response_format={"type": "json_object"},
    )

    [call] = calls
    assert call["model"] == sent_model
    assert call["response_format"] == {"type": "json_object"}
    if thinking is None:
        assert "extra_body" not in call
    else:
        assert call["extra_body"] == {"thinking": {"type": thinking}}


def test_legacy_llm_jobs_migrate_through_shared_client(fake_sdk):
    calls, message = fake_sdk
    message.content = '[null,{"id":"anchor","summary":"摘要"}]'

    assert Summarizer().summarize_batch([{"id": "anchor"}]) == {
        "anchor": {"id": "anchor", "summary": "摘要"}
    }
    message.content = '{"edges":[]}'
    assert EdgeExtractor().extract({"id": "anchor"}, []) == []

    assert [call["max_tokens"] for call in calls] == [4000, 1200]
    assert all(call["model"] == "deepseek-flash" for call in calls)
    assert all(call["extra_body"] == {"thinking": {"type": "disabled"}} for call in calls)


def test_edges_require_evidence_from_an_original_prompted_card(fake_sdk):
    _, message = fake_sdk
    message.content = """{"edges":[
        {"src":"a","dst":"b","type":"explains","confidence":0.99,"evidence":"尾首"},
        {"src":"a","dst":"b","type":"explains","confidence":"NaN","evidence":"末尾"},
        {"src":"b","dst":"c","type":"explains","confidence":0.95,"evidence":"首部"},
        {"src":"a","dst":"b","type":"explains","confidence":0.8,"evidence":"末尾"}
    ]}"""

    edges = EdgeExtractor(max_out=1).extract(
        {"id": "a", "summary": "末尾"},
        [{"id": "b", "summary": "首部"}, {"id": "c", "summary": "其他"}],
    )

    assert [(edge["src"], edge["dst"], edge["confidence"]) for edge in edges] == [
        ("a", "b", 0.8)
    ]
