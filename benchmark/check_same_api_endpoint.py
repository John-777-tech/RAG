"""Verify the configured API without printing credentials or provider errors."""
import json
import os
from pathlib import Path
from urllib.parse import urlsplit

from dotenv import load_dotenv
from openai import OpenAI

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
client = OpenAI(api_key=os.getenv("ARK_API_KEY") or os.environ["OPENAI_API_KEY"],
                base_url=os.environ["BASE_URL"], max_retries=0, timeout=20)
try:
    result = client.chat.completions.create(
        model=os.environ["MODEL_NAME"], temperature=0, max_tokens=32,
        messages=[{"role": "user", "content": "Return exactly SAME_API_OK"}],
        extra_body={"thinking": {"type": "disabled"}})
    report = {"ok": result.choices[0].message.content.strip() == "SAME_API_OK", "model": result.model,
              "endpoint_host": urlsplit(os.environ["BASE_URL"]).hostname,
              "finish_reason": result.choices[0].finish_reason}
except Exception as error:
    report = {"ok": False, "error_type": type(error).__name__, "status": getattr(error, "status_code", None),
              "cause_type": type(error.__cause__).__name__ if error.__cause__ else None}
path = ROOT / "work/same_api_100/endpoint_check.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(report, indent=2))
print(json.dumps(report))
raise SystemExit(0 if report["ok"] else 1)
