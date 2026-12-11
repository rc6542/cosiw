"""Minimal authenticated Google Cloud REST client (uses the ``gcloud`` CLI for a token)."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen

TIMEOUT_SECONDS = 180


class Cloud:
    """Holds an access token from ``gcloud auth print-access-token``."""

    def __init__(self) -> None:
        executable = shutil.which("gcloud")
        if not executable:
            raise ValueError("Install the Google Cloud CLI and run `gcloud auth login` first.")
        result = subprocess.run([executable, "auth", "print-access-token"], capture_output=True, text=True)
        if result.returncode or not result.stdout.strip():
            raise ValueError("Google Cloud authentication unavailable. Run `gcloud auth login`.")
        self.token = result.stdout.strip()

    def call(
        self,
        url: str,
        data: dict | bytes | None = None,
        raw: bool = False,
        content_type: str = "application/json",
        extra_headers: dict | None = None,
    ):
        """POST (with ``data``) or GET ``url``; returns parsed JSON, or bytes when ``raw``."""
        if isinstance(data, dict):
            data = json.dumps(data).encode("utf-8")
        headers = {"Authorization": "Bearer " + self.token, "Content-Type": content_type, **(extra_headers or {})}
        try:
            with urlopen(Request(url, data=data, headers=headers), timeout=TIMEOUT_SECONDS) as response:
                content = response.read()
        except HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace").replace(self.token, "[REDACTED]")
            raise ValueError(f"Google Cloud HTTP {exc.code}: {detail}") from None
        return content if raw else json.loads(content)


def vertex_endpoint(location: str) -> str:
    """Vertex AI REST base URL for a location ('global' or a region)."""
    if not re.fullmatch(r"[a-z0-9-]+", location):
        raise ValueError("Invalid location.")
    return f"https://{'' if location == 'global' else location + '-'}aiplatform.googleapis.com/v1/"


def gcs_parts(uri: str) -> tuple[str, str]:
    """Split ``gs://bucket/path`` into (bucket, path)."""
    parsed = urlsplit(uri)
    if parsed.scheme != "gs" or not re.fullmatch(r"[a-z0-9._-]+", parsed.netloc) or parsed.query or parsed.fragment:
        raise ValueError("Expected a gs://bucket/path URI.")
    return parsed.netloc, parsed.path.lstrip("/")
