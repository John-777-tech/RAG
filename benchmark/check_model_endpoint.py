"""Check the configured model without printing credentials."""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
from openai import OpenAI


def check_endpoint() -> dict:
    root = Path(__file__).resolve().parents[1]
    load_dotenv(root / ".env")
    key = os.getenv("ARK_API_KEY") or os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("BASE_URL")
    model = os.getenv("MODEL_NAME")
    if not all((key, base_url, model)):
        raise RuntimeError("Missing API key, BASE_URL, or MODEL_NAME")
    started = time.perf_counter()
    client = OpenAI(api_key=key, base_url=base_url, timeout=45, max_retries=0)
    try:
        response = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": "Reply with only OK."}],
            max_tokens=128,
            temperature=0,
        )
        content = response.choices[0].message.content or ""
        report = {
            "ok": bool(content.strip()),
            "endpoint_host": urlsplit(base_url).hostname,
            "requested_model": model,
            "response_model": response.model,
            "elapsed_seconds": round(time.perf_counter() - started, 3),
            "nonempty_response": bool(content.strip()),
            "usage": response.usage.model_dump() if response.usage else None,
        }
    except Exception as exc:
        report = {
            "ok": False,
            "endpoint_host": urlsplit(base_url).hostname,
            "requested_model": model,
            "error_type": type(exc).__name__,
            "status_code": getattr(exc, "status_code", None),
            "elapsed_seconds": round(time.perf_counter() - started, 3),
        }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    output = root / "work/optimized_run/endpoint_check.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


if __name__ == "__main__":
    raise SystemExit(0 if check_endpoint()["ok"] else 1)
