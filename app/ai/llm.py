"""Shared Gemini helpers: client creation and generation with model fallback."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parents[2] / ".env")

DEFAULT_MODELS = "gemini-2.5-flash-lite"


class QuotaExhausted(RuntimeError):
    """Every configured model returned 429 (quota) or 404 (unknown model)."""


def make_client():
    """Gemini client using GEMINI_API_KEY from .env (local) or the environment (cloud)."""
    from google import genai
    from google.genai import types

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is missing. Put it in the .env file at the repo root.")
    return genai.Client(api_key=api_key, http_options=types.HttpOptions(api_version="v1beta"))


def model_chain(models: str | None = None) -> list[str]:
    """Models to try in order, from a comma-separated string (GEMINI_MODEL in .env).
    Each free-tier model has its OWN daily quota, so later models are backups."""
    raw = models or os.getenv("GEMINI_MODEL", DEFAULT_MODELS)
    return [m.strip() for m in raw.split(",") if m.strip()]


def generate(client, models: list[str], prompt: str, temperature: float = 0) -> tuple[str, str]:
    """Return (text, model_used). On 429 (quota) or 404 (unknown model), try the next model."""
    from google.genai import types

    last_error = None
    for model in models:
        try:
            resp = client.models.generate_content(
                model=model,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=temperature),
            )
            return resp.text or "", model
        except Exception as e:
            if getattr(e, "code", None) not in (404, 429):
                raise
            last_error = e
    raise QuotaExhausted(f"All models unavailable or out of quota: {models}") from last_error
