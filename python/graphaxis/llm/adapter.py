"""Universal LLM adapter for Ollama, llama.cpp, vLLM, LM Studio, FastAPI gateways, and OpenAI."""

from __future__ import annotations

import ipaddress
import os
from dataclasses import dataclass
from typing import Callable, Optional
from urllib.parse import urlparse

import httpx

_BLOCKED_METADATA_HOSTS = {
    "169.254.169.254",
    "100.100.100.200",
    "fd00:ec2::254",
    "metadata.google.internal",
    "metadata.internal",
}


def _parse_ip_lenient(host: str) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Parse standard, IPv4-mapped IPv6, decimal, hex, and octal IP representations."""
    h = host.strip().rstrip(".").strip("[]")
    try:
        ip = ipaddress.ip_address(h)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            return ip.ipv4_mapped
        return ip
    except ValueError:
        pass
    # Handle integer / hex / octal IPv4 literals (e.g. 2852039166, 0xa9fea9fe, 2130706433)
    try:
        if h.lower().startswith("0x"):
            val = int(h, 16)
            if 0 <= val <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(val)
        elif h.isdigit():
            val = int(h, 10)
            if 0 <= val <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(val)
    except ValueError:
        pass
    return None


def validate_llm_base_url(base_url: str) -> str:
    """Restrict LLM URLs to http/https and block cloud-metadata / SSRF bypass targets."""
    cleaned = (base_url or "").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid LLM base_url '{base_url}': only http:// and https:// URLs are allowed.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("LLM base_url must not contain embedded credentials.")
    host = parsed.hostname.lower().rstrip(".")
    if host in _BLOCKED_METADATA_HOSTS:
        raise ValueError(f"Blocked LLM host '{host}' (SSRF metadata guard).")
    ip = _parse_ip_lenient(host)
    if ip is not None:
        if str(ip) in _BLOCKED_METADATA_HOSTS or (ip.is_link_local and str(ip).startswith("169.254.")):
            raise ValueError(f"Blocked LLM IP '{ip}' (SSRF metadata guard).")
    if os.environ.get("GRAPHAXIS_BLOCK_PRIVATE_LLM_URLS") == "1":
        if host == "localhost" or host.endswith(".localhost"):
            raise ValueError("localhost blocked by GRAPHAXIS_BLOCK_PRIVATE_LLM_URLS=1.")
        if ip is not None and (
            ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved or ip.is_unspecified or ip.is_multicast
        ):
            raise ValueError(f"Private LLM IP '{ip}' blocked by GRAPHAXIS_BLOCK_PRIVATE_LLM_URLS=1.")
    return cleaned


@dataclass
class LLMConfig:
    provider: str = "openai-compatible"  # openai-compatible | ollama | mock
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen2.5:14b"
    api_key: Optional[str] = None
    timeout_s: float = 60.0
    temperature: float = 0.25
    max_tokens: int = 2048


class LLMClient:
    """Thin HTTP client covering 99% of local & cloud LLM backends."""

    def __init__(
        self,
        config: LLMConfig,
        *,
        mock_fn: Optional[Callable[[list[dict[str, str]]], str]] = None,
    ) -> None:
        self.config = config
        self._mock_fn = mock_fn

    def chat(self, messages: list[dict[str, str]]) -> str:
        prov = self.config.provider.lower()
        if prov == "mock":
            if self._mock_fn is None:
                raise RuntimeError("Mock LLMClient requires `mock_fn`.")
            return self._mock_fn(messages)

        base = validate_llm_base_url(self.config.base_url)
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"

        if prov == "ollama":
            url = f"{base}/api/chat" if not base.endswith("/api/chat") else base
            payload = {
                "model": self.config.model,
                "messages": messages,
                "stream": False,
                "options": {
                    "temperature": self.config.temperature,
                    "num_predict": self.config.max_tokens,
                },
            }
            with httpx.Client(timeout=self.config.timeout_s) as cli:
                resp = cli.post(url, json=payload, headers=headers)
                resp.raise_for_status()
                data = resp.json()
                return str(data.get("message", {}).get("content", "")).strip()

        # Default: OpenAI-compatible (/v1/chat/completions)
        if base.endswith("/chat/completions"):
            url = base
        elif base.endswith("/v1"):
            url = f"{base}/chat/completions"
        else:
            url = f"{base}/v1/chat/completions"

        payload = {
            "model": self.config.model,
            "messages": messages,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "stream": False,
        }
        with httpx.Client(timeout=self.config.timeout_s) as cli:
            resp = cli.post(url, json=payload, headers=headers)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                raise RuntimeError("LLM returned empty choices array.")
            return str(choices[0].get("message", {}).get("content", "")).strip()

    def probe(self) -> dict[str, object]:
        """Lightweight connectivity check."""
        prov = self.config.provider.lower()
        if prov == "mock":
            return {"ok": True, "provider": "mock", "model": self.config.model}
        base = validate_llm_base_url(self.config.base_url)
        headers = {"Authorization": f"Bearer {self.config.api_key}"} if self.config.api_key else {}
        url = f"{base}/api/tags" if prov == "ollama" else (f"{base}/models" if base.endswith("/v1") else f"{base}/v1/models")
        try:
            with httpx.Client(timeout=min(5.0, self.config.timeout_s)) as cli:
                resp = cli.get(url, headers=headers)
                return {"ok": resp.status_code < 400, "status_code": resp.status_code, "url": url}
        except Exception as exc:
            return {"ok": False, "error": str(exc), "url": url}
