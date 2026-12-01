import io
import ipaddress
import socket
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from pypdf import PdfReader

from voice_agent.kb.types import KBSourceType


class ExtractionError(Exception):
    """Raised when text cannot be extracted from a Knowledge Base source."""


def _is_disallowed_ip(ip_str: str) -> bool:
    ip = ipaddress.ip_address(ip_str)
    return (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def _validate_url_target(url: str, *, allow_private_urls: bool) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ExtractionError("URL must use http or https with a valid hostname")

    if allow_private_urls:
        return

    hostname = parsed.hostname
    try:
        # Check literal IP first before DNS resolution
        if _is_disallowed_ip(hostname):
            raise ExtractionError("URL points to a disallowed private or loopback IP address")
        return
    except ValueError:
        pass

    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        addr_infos = socket.getaddrinfo(hostname, port)
    except socket.gaierror as exc:
        raise ExtractionError(f"Failed to resolve URL hostname {hostname!r}") from exc

    for info in addr_infos:
        resolved_ip = str(info[4][0])
        if _is_disallowed_ip(resolved_ip):
            raise ExtractionError("URL resolves to a disallowed private or loopback IP address")


def _extract_plain_text(raw_bytes: bytes | None) -> str:
    if raw_bytes is None:
        raise ExtractionError("Missing text payload")
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ExtractionError("Text content must be valid UTF-8") from exc
    cleaned = text.strip()
    if not cleaned:
        raise ExtractionError("Source text is empty")
    return cleaned


def _extract_pdf_text(raw_bytes: bytes | None) -> str:
    if not raw_bytes:
        raise ExtractionError("Empty PDF payload")
    try:
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages = [page.extract_text() or "" for page in reader.pages]
    except Exception as exc:
        raise ExtractionError(f"Failed to parse PDF document: {exc}") from exc
    cleaned = "\n\n".join(p.strip() for p in pages if p.strip()).strip()
    if not cleaned:
        raise ExtractionError("PDF contains no extractable text")
    return cleaned


async def _read_bounded_response(response: httpx.Response, max_bytes: int) -> bytes:
    content_length = response.headers.get("content-length")
    if content_length is not None and content_length.isdigit() and int(content_length) > max_bytes:
        raise ExtractionError(f"URL response exceeds maximum allowed size of {max_bytes} bytes")

    buf = bytearray()
    async for chunk in response.aiter_bytes():
        buf.extend(chunk)
        if len(buf) > max_bytes:
            raise ExtractionError(f"URL response exceeds maximum allowed size of {max_bytes} bytes")
    return bytes(buf)


async def _extract_url_text(
    url: str | None,
    *,
    http_client: httpx.AsyncClient | None,
    timeout_s: float,
    allow_private_urls: bool,
    max_bytes: int,
) -> str:
    if not url:
        raise ExtractionError("Missing source URL")
    _validate_url_target(url, allow_private_urls=allow_private_urls)

    owns_client = http_client is None
    client = http_client or httpx.AsyncClient(timeout=timeout_s, follow_redirects=False)
    try:
        current_url = url
        content_type = ""
        body_bytes = b""
        for _ in range(5):
            async with client.stream("GET", current_url, follow_redirects=False) as response:
                if response.is_redirect and "location" in response.headers:
                    next_url = str(response.url.join(response.headers["location"]))
                    _validate_url_target(next_url, allow_private_urls=allow_private_urls)
                    current_url = next_url
                    continue
                response.raise_for_status()
                content_type = response.headers.get("content-type", "").lower()
                body_bytes = await _read_bounded_response(response, max_bytes)
                break
        else:
            raise ExtractionError("Too many redirects while fetching URL")
    except ExtractionError:
        raise
    except httpx.HTTPError as exc:
        raise ExtractionError(f"Failed to fetch URL {url!r}: {exc}") from exc
    finally:
        if owns_client:
            await client.aclose()

    body_text = body_bytes.decode("utf-8", errors="replace")
    if "html" in content_type or "<html" in body_text.lower():
        soup = BeautifulSoup(body_text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        extracted = "\n".join(
            line.strip() for line in soup.get_text(separator="\n").splitlines() if line.strip()
        )
    else:
        extracted = body_text.strip()

    if not extracted:
        raise ExtractionError("Fetched URL contained no extractable text")
    return extracted


async def extract_source_text(
    *,
    source_type: KBSourceType,
    raw_bytes: bytes | None,
    source_uri: str | None,
    http_client: httpx.AsyncClient | None = None,
    timeout_s: float = 10.0,
    allow_private_urls: bool = False,
    max_url_bytes: int = 15 * 1024 * 1024,
) -> str:
    """Extract normalized text from a text, markdown, pdf, or url source."""
    if source_type in ("text", "markdown"):
        return _extract_plain_text(raw_bytes)
    if source_type == "pdf":
        return _extract_pdf_text(raw_bytes)
    if source_type == "url":
        return await _extract_url_text(
            source_uri,
            http_client=http_client,
            timeout_s=timeout_s,
            allow_private_urls=allow_private_urls,
            max_bytes=max_url_bytes,
        )
    raise ExtractionError(f"Unsupported source_type: {source_type!r}")
