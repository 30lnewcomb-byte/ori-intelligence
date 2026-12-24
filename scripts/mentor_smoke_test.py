"""One-shot, non-training smoke test for Ori Mentor.

Uses only the server-side Render environment variables. Never prints the API
key or request headers. Failures are reported but do not block deployment.
"""
from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit, urlunsplit
from urllib.request import Request, urlopen


def emit(status: str, **details: object) -> None:
    print("ORI_MENTOR_SMOKE_TEST " + json.dumps({"status": status, **details}, sort_keys=True))


def main() -> int:
    base_url = os.getenv("ORI_MENTOR_BASE_URL", "").strip().rstrip("/")
    api_key = os.getenv("ORI_MENTOR_API_KEY", "").strip()
    if not base_url or not api_key:
        emit("skipped", reason="missing_server_side_configuration")
        return 0

    parts = urlsplit(base_url)
    if parts.scheme != "https" or not parts.netloc or not parts.path.rstrip("/").endswith("/v1"):
        emit("failed", stage="configuration", reason="mentor_base_url_must_be_https_and_end_in_v1")
        return 0

    health_path = parts.path.rstrip("/")[:-3] + "/health"
    health_url = urlunsplit((parts.scheme, parts.netloc, health_path, "", ""))
    chat_url = base_url + "/chat/completions"

    try:
        with urlopen(Request(health_url, headers={"Accept": "application/json"}), timeout=120) as response:
            if response.status != 200:
                emit("failed", stage="health", http_status=response.status)
                return 0
    except HTTPError as exc:
        emit("failed", stage="health", http_status=exc.code)
        return 0
    except (URLError, TimeoutError, OSError) as exc:
        emit("failed", stage="health", error_type=type(exc).__name__)
        return 0

    payload = {
        "model": "ori-mentor",
        "messages": [
            {"role": "user", "content": "Respond with exactly this token: ORI_MENTOR_HEALTHCHECK_OK"}
        ],
        "temperature": 0.0,
        "max_tokens": 24,
        "stream": False,
    }
    request = Request(
        chat_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
        method="POST",
    )
    try:
        with urlopen(request, timeout=120) as response:
            result = json.loads(response.read().decode("utf-8"))
        content = result["choices"][0]["message"]["content"]
        if not isinstance(content, str) or not content.strip():
            emit("failed", stage="inference", reason="empty_or_unexpected_response")
            return 0
        emit("passed", health_http_status=200, authenticated_inference_http_status=200,
             response_nonempty=True, response_chars=len(content))
    except HTTPError as exc:
        emit("failed", stage="authenticated_inference", http_status=exc.code)
    except (URLError, TimeoutError, OSError) as exc:
        emit("failed", stage="authenticated_inference", error_type=type(exc).__name__)
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, IndexError, TypeError) as exc:
        emit("failed", stage="response_validation", error_type=type(exc).__name__)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
