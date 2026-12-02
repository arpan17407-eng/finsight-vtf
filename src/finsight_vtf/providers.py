"""Pluggable live multimodal LLM provider adapters (zero external SDK dependencies)."""
from __future__ import annotations

import base64
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


def load_dotenv(env_path: Path | None = None) -> None:
    """Load key=value pairs from .env without overriding already-set env vars."""
    path = env_path or (Path.cwd() / ".env")
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


def available_live_providers() -> dict[str, bool]:
    load_dotenv()
    return {
        "openrouter": bool(os.environ.get("OPENROUTER_API_KEY")),
        "gemini": bool(os.environ.get("GEMINI_API_KEY")),
        "openai": bool(os.environ.get("OPENAI_API_KEY")),
        "anthropic": bool(os.environ.get("ANTHROPIC_API_KEY")),
    }


def build_vlm_prompt(question: str, format_hint: str) -> str:
    return (
        "You are auditing a quantitative financial dashboard image.\n"
        "Carefully inspect the axes, units, legends, visual patterns, and panels.\n"
        f"Question:\n{question}\n\n"
        f"Output Format Requirement:\n{format_hint}\n"
        "Respond concisely with ONLY the requested answer (or JSON object/list if requested)."
    )


def _encode_image_b64(image_path: Path) -> str:
    return base64.b64encode(image_path.read_bytes()).decode("ascii")


def _post_json(url: str, headers: dict[str, str], payload: dict[str, Any], timeout: int = 90) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def query_live_vlm(model_spec: str, image_path: Path, prompt: str) -> tuple[str, float]:
    """Query a live multimodal model.

    `model_spec` uses `<provider>/<model_name>`, e.g.:
      - `openrouter/google/gemini-2.5-pro`
      - `gemini/gemini-2.5-flash`
      - `openai/gpt-4.1`
      - `anthropic/claude-sonnet-4-20250514`
    """
    load_dotenv()
    if "/" not in model_spec:
        raise ValueError(f"Expected '<provider>/<model>', got: {model_spec}")
    provider, model_name = model_spec.split("/", 1)
    b64 = _encode_image_b64(image_path)
    t0 = time.perf_counter()

    if provider == "openrouter":
        key = os.environ.get("OPENROUTER_API_KEY", "")
        if not key:
            raise RuntimeError("OPENROUTER_API_KEY is not set.")
        data = _post_json(
            "https://openrouter.ai/api/v1/chat/completions",
            {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            {
                "model": model_name,
                "temperature": 0.0,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }],
            },
        )
        text = data["choices"][0]["message"]["content"]

    elif provider == "openai":
        key = os.environ.get("OPENAI_API_KEY", "")
        if not key:
            raise RuntimeError("OPENAI_API_KEY is not set.")
        data = _post_json(
            "https://api.openai.com/v1/chat/completions",
            {"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
            {
                "model": model_name,
                "temperature": 0.0,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}},
                    ],
                }],
            },
        )
        text = data["choices"][0]["message"]["content"]

    elif provider == "gemini":
        key = os.environ.get("GEMINI_API_KEY", "")
        if not key:
            raise RuntimeError("GEMINI_API_KEY is not set.")
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_name}:generateContent?key={key}"
        data = _post_json(
            url,
            {"Content-Type": "application/json"},
            {
                "contents": [{
                    "parts": [
                        {"text": prompt},
                        {"inline_data": {"mime_type": "image/png", "data": b64}},
                    ]
                }],
                "generationConfig": {"temperature": 0.0},
            },
        )
        text = data["candidates"][0]["content"]["parts"][0]["text"]

    elif provider == "anthropic":
        key = os.environ.get("ANTHROPIC_API_KEY", "")
        if not key:
            raise RuntimeError("ANTHROPIC_API_KEY is not set.")
        data = _post_json(
            "https://api.anthropic.com/v1/messages",
            {
                "x-api-key": key,
                "anthropic-version": "2023-06-01",
                "Content-Type": "application/json",
            },
            {
                "model": model_name,
                "max_tokens": 512,
                "temperature": 0.0,
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": b64}},
                        {"type": "text", "text": prompt},
                    ],
                }],
            },
        )
        text = data["content"][0]["text"]

    else:
        raise ValueError(f"Unsupported provider '{provider}'. Use openrouter, gemini, openai, or anthropic.")

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return text.strip(), latency_ms
