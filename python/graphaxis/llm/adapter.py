"""Universal LLM adapter for Ollama, llama.cpp, vLLM, LM Studio, FastAPI gateways, and OpenAI."""

from __future__ import annotations

import ipaddress
import os
import re
import socket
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
_BEARER_RE = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{6,}")
_SK_TOKEN_RE = re.compile(r"\bsk-[A-Za-z0-9_-]{12,}")
_GH_TOKEN_RE = re.compile(r"\bgh[pousr]_[A-Za-z0-9]{12,}")
_URL_CRED_RE = re.compile(r"(://)[^/\s:@]+:[^/\s@]+@")
_KV_SECRET_RE = re.compile(r"(?i)(api[_-]?key|token|secret|password)\s*[=:]\s*['\"]?[^\s'\",;&]+")
_ABS_PATH_RE = re.compile(r"(?<![A-Za-z0-9])/(?:home|root|etc|tmp|var|opt|usr|proc|sys)/[^\s'\",:);]+")


def sanitize_error_message(exc: object, *, max_len: int = 240) -> str:
    """Redact secrets, API keys, GitHub tokens, URL credentials, bearer tokens, and local paths."""
    msg = str(exc)
    msg = _BEARER_RE.sub(r"\1[REDACTED]", msg)
    msg = _SK_TOKEN_RE.sub("sk-[REDACTED]", msg)
    msg = _GH_TOKEN_RE.sub("gh_[REDACTED]", msg)
    msg = _URL_CRED_RE.sub(r"\1[REDACTED]@", msg)
    msg = _KV_SECRET_RE.sub(r"\1=[REDACTED]", msg)
    msg = _ABS_PATH_RE.sub("[PATH]", msg)
    msg = " ".join(msg.split())
    if len(msg) > max_len:
        return msg[: max_len - 3] + "..."
    return msg


def _is_metadata_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    s = str(ip).lower()
    if s in _BLOCKED_METADATA_HOSTS:
        return True
    if isinstance(ip, ipaddress.IPv4Address) and ip in ipaddress.ip_network("169.254.0.0/16"):
        return True
    if isinstance(ip, ipaddress.IPv6Address) and ip.is_link_local:
        return True
    return False


def _is_private_or_special_ip(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    return bool(
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_unspecified
        or ip.is_multicast
    )


def _parse_ip_lenient(host: str) -> Optional[ipaddress.IPv4Address | ipaddress.IPv6Address]:
    """Parse standard, IPv4-mapped IPv6, decimal, hex, octal, and shorthand IPv4 representations."""
    h = host.strip().rstrip(".").strip("[]")
    if not h:
        return None
    try:
        ip = ipaddress.ip_address(h)
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
            return ip.ipv4_mapped
        return ip
    except ValueError:
        pass
    # Handle integer / hex IPv4 literals (e.g. 2852039166, 0xa9fea9fe, 2130706433)
    try:
        if h.lower().startswith("0x") and "." not in h:
            val = int(h, 16)
            if 0 <= val <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(val)
        elif h.isdigit():
            val = int(h, 10)
            if 0 <= val <= 0xFFFFFFFF:
                return ipaddress.IPv4Address(val)
    except ValueError:
        pass
    # Handle dotted-octal, dotted-hex, and shorthand IPv4 via socket.inet_aton
    try:
        packed = socket.inet_aton(h)
        return ipaddress.IPv4Address(packed)
    except OSError:
        pass
    return None


def validate_service_url(base_url: str, *, env_flag: str = "GRAPHAXIS_BLOCK_PRIVATE_LLM_URLS") -> str:
    """Restrict external HTTP(S) URLs and block cloud-metadata / DNS / SSRF bypass targets."""
    cleaned = (base_url or "").strip().rstrip("/")
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Invalid service URL '{sanitize_error_message(base_url)}': only http:// and https:// URLs are allowed.")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Service URL must not contain embedded credentials.")
    host = parsed.hostname.lower().rstrip(".")
    if host in _BLOCKED_METADATA_HOSTS:
        raise ValueError(f"Blocked host '{host}' (SSRF metadata guard).")

    block_private = (
        os.environ.get(env_flag) == "1"
        or os.environ.get("GRAPHAXIS_BLOCK_PRIVATE_URLS") == "1"
    )
    ip = _parse_ip_lenient(host)
    if ip is not None:
        if _is_metadata_ip(ip):
            raise ValueError(f"Blocked IP '{ip}' (SSRF metadata guard).")
        if block_private and _is_private_or_special_ip(ip):
            raise ValueError(f"Private IP '{ip}' blocked by {env_flag}=1.")
    else:
        if block_private and (host == "localhost" or host.endswith(".localhost")):
            raise ValueError(f"localhost blocked by {env_flag}=1.")
        # Best-effort DNS resolution guard (catches domains pointing at metadata/private IPs)
        try:
            infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
        except OSError:
            infos = []
        for _fam, _typ, _proto, _canon, sockaddr in infos:
            try:
                rip = ipaddress.ip_address(sockaddr[0])
            except (ValueError, IndexError):
                continue
            if _is_metadata_ip(rip):
                raise ValueError(f"Host '{host}' resolves to blocked metadata IP '{rip}' (SSRF guard).")
            if block_private and _is_private_or_special_ip(rip):
                raise ValueError(f"Host '{host}' resolves to private IP '{rip}' (blocked by {env_flag}=1).")
    return cleaned


def validate_llm_base_url(base_url: str) -> str:
    """Restrict LLM URLs to http/https and block cloud-metadata / SSRF bypass targets."""
    return validate_service_url(base_url, env_flag="GRAPHAXIS_BLOCK_PRIVATE_LLM_URLS")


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
            with httpx.Client(timeout=self.config.timeout_s, follow_redirects=False) as cli:
                resp = cli.post(url, json=payload, headers=headers)
                if 300 <= resp.status_code < 400:
                    raise RuntimeError("LLM endpoint returned an HTTP redirect (blocked by SSRF guard).")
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
        with httpx.Client(timeout=self.config.timeout_s, follow_redirects=False) as cli:
            resp = cli.post(url, json=payload, headers=headers)
            if 300 <= resp.status_code < 400:
                raise RuntimeError("LLM endpoint returned an HTTP redirect (blocked by SSRF guard).")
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
            with httpx.Client(timeout=min(5.0, self.config.timeout_s), follow_redirects=False) as cli:
                resp = cli.get(url, headers=headers)
                if 300 <= resp.status_code < 400:
                    return {"ok": False, "status_code": resp.status_code, "error": "Redirect blocked by SSRF guard."}
                return {"ok": resp.status_code < 400, "status_code": resp.status_code}
        except Exception as exc:
            return {"ok": False, "error": sanitize_error_message(exc)}
