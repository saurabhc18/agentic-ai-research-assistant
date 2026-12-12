import os
from typing import Any

from dotenv import load_dotenv
import httpx
from langchain_ollama import ChatOllama
from langchain_openai import ChatOpenAI
from pydantic import BaseModel

load_dotenv()


PROVIDER_PRESETS: dict[str, dict[str, str]] = {
    "ollama": {
        "label": "Local Ollama (Free, On-Device)",
        "default_model": "qwen2.5:3b",
        "base_url": "",
        "env_key": "",
    },
    "groq": {
        "label": "Groq (OpenAI-Compatible API)",
        "default_model": "llama-3.1-8b-instant",
        "base_url": "https://api.groq.com/openai/v1",
        "env_key": "GROQ_API_KEY",
    },
    "gemini": {
        "label": "Google Gemini (OpenAI-Compatible API)",
        "default_model": "gemini-2.5-flash",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "env_key": "GEMINI_API_KEY",
    },
    "openai": {
        "label": "OpenAI API",
        "default_model": "gpt-4o-mini",
        "base_url": "https://api.openai.com/v1",
        "env_key": "OPENAI_API_KEY",
    },
    "openai_compatible": {
        "label": "Custom OpenAI-Compatible Endpoint",
        "default_model": "gpt-4o-mini",
        "base_url": "",
        "env_key": "OPENAI_API_KEY",
    },
}


class LLMConfig(BaseModel):
    """Configuration for selecting an LLM provider and model."""

    provider: str = "ollama"
    model: str = ""
    api_key: str = ""
    base_url: str = ""

    def resolved(self) -> "LLMConfig":
        provider = (self.provider or os.getenv("LLM_PROVIDER", "ollama")).strip().lower()
        if provider not in PROVIDER_PRESETS:
            provider = "ollama"

        preset = PROVIDER_PRESETS[provider]

        if provider == "ollama":
            model = (
                self.model.strip()
                or os.getenv("OLLAMA_MODEL", "").strip()
                or preset["default_model"]
            )
            base_url = (
                self.base_url.strip()
                or os.getenv("OLLAMA_BASE_URL", "").strip()
            )
            return LLMConfig(
                provider=provider,
                model=model,
                api_key="",
                base_url=base_url,
            )

        model = (
            self.model.strip()
            or os.getenv("LLM_MODEL", "").strip()
            or os.getenv("OPENAI_MODEL", "").strip()
            or preset["default_model"]
        )
        base_url = (
            self.base_url.strip()
            or os.getenv("OPENAI_BASE_URL", "").strip()
            or preset["base_url"]
        )
        env_key_name = preset["env_key"]
        api_key = (
            self.api_key.strip()
            or (os.getenv(env_key_name, "").strip() if env_key_name else "")
            or os.getenv("OPENAI_API_KEY", "").strip()
        )

        return LLMConfig(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url,
        )

    def public_summary(self) -> dict[str, str]:
        """Return safe config metadata without exposing API keys."""
        resolved = self.resolved()
        return {
            "provider": resolved.provider,
            "model": resolved.model,
            "base_url": resolved.base_url,
        }


def build_llm_pair(
    config: LLMConfig | dict | None = None,
) -> tuple[Any, Any]:
    """
    Build (general_llm, writer_llm) for the configured provider.
    general_llm uses temperature=0.0 for deterministic planning/analysis/review;
    writer_llm uses temperature=0.2 with a higher output token limit.
    """

    if config is None:
        raw_config = LLMConfig(provider=os.getenv("LLM_PROVIDER", "ollama"))
    elif isinstance(config, dict):
        raw_config = LLMConfig(**config)
    else:
        raw_config = config

    resolved = raw_config.resolved()

    if resolved.provider == "ollama":
        ollama_kwargs: dict[str, Any] = {}
        if resolved.base_url:
            ollama_kwargs["base_url"] = resolved.base_url

        general_llm = ChatOllama(
            model=resolved.model,
            temperature=0.0,
            num_predict=768,
            num_ctx=4096,
            **ollama_kwargs,
        )
        writer_llm = ChatOllama(
            model=resolved.model,
            temperature=0.2,
            num_predict=1400,
            num_ctx=6144,
            **ollama_kwargs,
        )
        return general_llm, writer_llm

    if not resolved.api_key:
        preset = PROVIDER_PRESETS[resolved.provider]
        env_hint = preset["env_key"] or "OPENAI_API_KEY"
        raise ValueError(
            f"API key required for provider '{resolved.provider}'. "
            f"Enter it in the sidebar or set {env_hint} in .env."
        )

    openai_kwargs: dict[str, Any] = {
        "model": resolved.model,
        "api_key": resolved.api_key,
    }
    if resolved.base_url:
        openai_kwargs["base_url"] = resolved.base_url

    general_llm = ChatOpenAI(
        temperature=0.0,
        max_tokens=2048,
        **openai_kwargs,
    )
    writer_llm = ChatOpenAI(
        temperature=0.2,
        max_tokens=4096,
        **openai_kwargs,
    )
    return general_llm, writer_llm


def extract_token_usage(message: Any) -> dict[str, int]:
    """
    Extract normalized token counts from a LangChain AIMessage or response dict.
    """

    empty = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    if message is None:
        return empty

    usage = getattr(message, "usage_metadata", None)
    if isinstance(usage, dict) and usage:
        in_tok = int(usage.get("input_tokens") or 0)
        out_tok = int(usage.get("output_tokens") or 0)
        tot_tok = int(usage.get("total_tokens") or (in_tok + out_tok))
        return {
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
        }

    resp_meta = getattr(message, "response_metadata", None)
    if isinstance(resp_meta, dict):
        token_usage = resp_meta.get("token_usage") or {}
        if isinstance(token_usage, dict) and token_usage:
            in_tok = int(token_usage.get("prompt_tokens") or 0)
            out_tok = int(token_usage.get("completion_tokens") or 0)
            tot_tok = int(token_usage.get("total_tokens") or (in_tok + out_tok))
            return {
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "total_tokens": tot_tok,
            }

        prompt_eval = int(resp_meta.get("prompt_eval_count") or 0)
        eval_count = int(resp_meta.get("eval_count") or 0)
        if prompt_eval or eval_count:
            return {
                "input_tokens": prompt_eval,
                "output_tokens": eval_count,
                "total_tokens": prompt_eval + eval_count,
            }

    return empty


NON_CHAT_MODEL_TOKENS = (
    "whisper",
    "tts",
    "guard",
    "moderation",
    "embedding",
    "dall-e",
    "sora",
    "imagen",
    "veo",
    "transcribe",
)


def fetch_available_models(
    provider: str,
    base_url: str = "",
    api_key: str = "",
) -> tuple[list[str], str]:
    """
    Query the configured provider's live model list endpoint so users
    only select models enabled for their account/local Ollama instance.
    Returns (model_ids, error_message).
    """

    cfg = LLMConfig(
        provider=provider,
        base_url=base_url,
        api_key=api_key,
    ).resolved()

    try:
        if cfg.provider == "ollama":
            root = (cfg.base_url or "http://localhost:11434").rstrip("/")
            with httpx.Client(timeout=2.5) as client:
                response = client.get(f"{root}/api/tags")
            if response.status_code != 200:
                return [], f"Ollama returned HTTP {response.status_code}"
            models = [
                item["name"]
                for item in response.json().get("models", [])
                if item.get("name")
            ]
            return sorted(set(models)), ""

        if not cfg.api_key:
            return [], "Enter an API key to fetch available models."

        if not cfg.base_url:
            return [], "Enter an API Base URL to fetch available models."

        endpoint = f"{cfg.base_url.rstrip('/')}/models"
        with httpx.Client(
            timeout=4.0,
            headers={"Authorization": f"Bearer {cfg.api_key}"},
        ) as client:
            response = client.get(endpoint)

        if response.status_code != 200:
            return [], f"Provider returned HTTP {response.status_code}"

        raw_models = response.json().get("data", [])
        filtered = []
        for item in raw_models:
            model_id = (item.get("id") or "").strip()
            if not model_id:
                continue
            lowered = model_id.lower()
            if any(token in lowered for token in NON_CHAT_MODEL_TOKENS):
                continue
            filtered.append(model_id)

        return sorted(set(filtered)), ""

    except Exception as error:
        return [], str(error)


def _unpack_structured_result(result: Any) -> tuple[Any, dict[str, int]]:
    if isinstance(result, dict) and "parsed" in result:
        parsed = result["parsed"]
        if parsed is None and result.get("parsing_error") is not None:
            raise result["parsing_error"]
        return parsed, extract_token_usage(result.get("raw"))
    return result, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}


def invoke_structured_with_usage(
    model_client: Any,
    schema: type[BaseModel],
    prompt: str,
) -> tuple[Any, dict[str, int]]:
    """
    Invoke structured output while capturing raw token usage when supported,
    falling back from strict json_schema to function_calling or json_mode
    when an OpenAI-compatible provider does not support json_schema.
    """

    try:
        structured = model_client.with_structured_output(schema, include_raw=True)
        return _unpack_structured_result(structured.invoke(prompt))
    except TypeError:
        structured = model_client.with_structured_output(schema)
        result = structured.invoke(prompt)
        return result, {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    except Exception as primary_error:
        status_code = getattr(primary_error, "status_code", None)
        # Never swallow auth/not-found errors as schema issues
        if status_code in (401, 403, 404):
            raise

        for method, extra_prompt in (
            ("function_calling", prompt),
            ("json_mode", f"{prompt}\n\nReturn valid JSON matching the required fields."),
        ):
            try:
                structured = model_client.with_structured_output(
                    schema,
                    method=method,
                    include_raw=True,
                )
                return _unpack_structured_result(structured.invoke(extra_prompt))
            except TypeError:
                raise primary_error
            except Exception as fallback_error:
                fb_status = getattr(fallback_error, "status_code", None)
                if fb_status in (401, 403, 404):
                    raise
                continue

        raise primary_error
