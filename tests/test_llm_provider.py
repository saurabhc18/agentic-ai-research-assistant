from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

from research_assistant.llm_provider import (
    LLMConfig,
    build_llm_pair,
    extract_token_usage,
    fetch_available_models,
    invoke_structured_with_usage,
)


class _DummySchema(BaseModel):
    answer: str


def test_llm_config_resolves_ollama_and_strips_api_key_in_summary(monkeypatch):

    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    cfg = LLMConfig(provider="ollama")
    resolved = cfg.resolved()

    assert resolved.provider == "ollama"
    assert resolved.model == "qwen2.5:3b"
    assert "api_key" not in cfg.public_summary()


def test_build_llm_pair_for_ollama_and_cloud_providers(monkeypatch):

    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)

    local_fast, local_writer = build_llm_pair(LLMConfig(provider="ollama", model="qwen2.5:3b"))
    assert isinstance(local_fast, ChatOllama)
    assert isinstance(local_writer, ChatOllama)

    with pytest.raises(ValueError, match="API key required"):
        build_llm_pair(LLMConfig(provider="groq"))

    groq_fast, groq_writer = build_llm_pair(
        LLMConfig(provider="groq", api_key="test-key-123")
    )
    assert isinstance(groq_fast, ChatOpenAI)
    assert isinstance(groq_writer, ChatOpenAI)
    assert groq_fast.model_name == "llama-3.1-8b-instant"
    assert groq_fast.openai_api_base == "https://api.groq.com/openai/v1"
    assert groq_fast.max_tokens == 2048
    assert groq_writer.max_tokens == 4096


def test_extract_token_usage_handles_standard_and_ollama_metadata():

    msg_standard = SimpleNamespace(
        usage_metadata={"input_tokens": 120, "output_tokens": 45, "total_tokens": 165},
        response_metadata={},
    )
    assert extract_token_usage(msg_standard) == {
        "input_tokens": 120,
        "output_tokens": 45,
        "total_tokens": 165,
    }

    msg_ollama = SimpleNamespace(
        usage_metadata=None,
        response_metadata={"prompt_eval_count": 200, "eval_count": 80},
    )
    assert extract_token_usage(msg_ollama) == {
        "input_tokens": 200,
        "output_tokens": 80,
        "total_tokens": 280,
    }


def test_invoke_structured_with_usage_captures_raw_tokens():

    raw_msg = SimpleNamespace(
        usage_metadata={"input_tokens": 50, "output_tokens": 20, "total_tokens": 70}
    )
    parsed_obj = _DummySchema(answer="ok")

    mock_structured = MagicMock()
    mock_structured.invoke.return_value = {"raw": raw_msg, "parsed": parsed_obj}
    mock_client = MagicMock()
    mock_client.with_structured_output.return_value = mock_structured

    parsed, usage = invoke_structured_with_usage(mock_client, _DummySchema, "hi")

    assert parsed.answer == "ok"
    assert usage["total_tokens"] == 70


def test_fetch_available_models_filters_non_chat_and_reads_ollama():

    mock_resp_groq = MagicMock()
    mock_resp_groq.status_code = 200
    mock_resp_groq.json.return_value = {
        "data": [
            {"id": "llama-3.1-8b-instant"},
            {"id": "whisper-large-v3"},
            {"id": "meta-llama/llama-prompt-guard-2-86m"},
            {"id": "openai/gpt-oss-120b"},
        ]
    }
    mock_client = MagicMock()
    mock_client.__enter__.return_value = mock_client
    mock_client.__exit__.return_value = False
    mock_client.get.return_value = mock_resp_groq

    with patch("research_assistant.llm_provider.httpx.Client", return_value=mock_client):
        models, err = fetch_available_models("groq", api_key="key-123")

    assert err == ""
    assert models == ["llama-3.1-8b-instant", "openai/gpt-oss-120b"]

    mock_resp_ollama = MagicMock()
    mock_resp_ollama.status_code = 200
    mock_resp_ollama.json.return_value = {
        "models": [{"name": "qwen2.5:3b"}, {"name": "llama3.2:3b"}]
    }
    mock_client.get.return_value = mock_resp_ollama

    with patch("research_assistant.llm_provider.httpx.Client", return_value=mock_client):
        ollama_models, ollama_err = fetch_available_models("ollama")

    assert ollama_err == ""
    assert ollama_models == ["llama3.2:3b", "qwen2.5:3b"]


def test_invoke_structured_with_usage_falls_back_to_function_calling():

    class _BadSchemaErr(Exception):
        status_code = 400

    raw_msg = SimpleNamespace(
        usage_metadata={"input_tokens": 30, "output_tokens": 10, "total_tokens": 40}
    )
    parsed_obj = _DummySchema(answer="fc-ok")

    failing_structured = MagicMock()
    failing_structured.invoke.side_effect = _BadSchemaErr("json_schema unsupported")

    fc_structured = MagicMock()
    fc_structured.invoke.return_value = {"raw": raw_msg, "parsed": parsed_obj}

    def fake_with_structured_output(schema, **kwargs):
        if kwargs.get("method") == "function_calling":
            return fc_structured
        return failing_structured

    mock_client = MagicMock()
    mock_client.with_structured_output.side_effect = fake_with_structured_output

    parsed, usage = invoke_structured_with_usage(mock_client, _DummySchema, "hi")

    assert parsed.answer == "fc-ok"
    assert usage["total_tokens"] == 40
