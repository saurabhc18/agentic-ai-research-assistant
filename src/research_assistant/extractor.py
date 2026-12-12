from concurrent.futures import ThreadPoolExecutor
import ipaddress
import re
from urllib.parse import urlparse

import httpx
from lxml import html as lxml_html


USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0.0.0 Safari/537.36"
)

SKIP_EXTENSIONS = (
    ".pdf", ".zip", ".tar", ".gz", ".png", ".jpg", ".jpeg",
    ".gif", ".webp", ".svg", ".mp4", ".mp3", ".docx", ".xlsx",
)

NOISE_TAGS = (
    "script", "style", "noscript", "svg", "nav", "header",
    "footer", "aside", "form", "iframe", "button",
)

BOILERPLATE_PHRASES = (
    "accept cookies",
    "cookie policy",
    "privacy policy",
    "sign in to",
    "subscribe to continue",
    "all rights reserved",
    "javascript is disabled",
)

INJECTION_PATTERNS = re.compile(
    r"(?i)(ignore\s+(all\s+)?previous\s+instructions|"
    r"disregard\s+(all\s+)?prior\s+instructions|"
    r"system\s+prompt\s*:|"
    r"you\s+are\s+now\s+(a|an)\b|"
    r"<\|im_start\|>|<\|im_end\|>)"
)


def is_safe_fetch_url(url: str) -> bool:
    """
    Allow only public HTTP(S) HTML-like URLs and block localhost/private IPs
    and common binary file extensions.
    """

    if not url:
        return False

    try:
        parsed = urlparse(url)
    except Exception:
        return False

    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return False

    hostname = (parsed.hostname or "").lower()
    if not hostname or hostname in ("localhost", "localhost.localdomain"):
        return False

    try:
        ip = ipaddress.ip_address(hostname)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False
    except ValueError:
        pass

    path = parsed.path.lower()
    if any(path.endswith(ext) for ext in SKIP_EXTENSIONS):
        return False

    return True


def sanitize_untrusted_text(text: str) -> str:
    """
    Remove control characters and filter common prompt-injection lines
    from untrusted web content.
    """

    if not text:
        return ""

    # Strip non-printable/zero-width characters except basic whitespace
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\u200b-\u200f\ufeff]", " ", text)

    safe_lines = []
    for line in cleaned.splitlines():
        stripped = " ".join(line.split())
        if not stripped:
            continue
        if INJECTION_PATTERNS.search(stripped):
            continue
        safe_lines.append(stripped)

    return "\n".join(safe_lines)


def extract_clean_text(html_content: str) -> str:
    """
    Extract readable article/main body text from raw HTML while stripping
    navigation, scripts, styles, and common boilerplate.
    """

    if not html_content or not html_content.strip():
        return ""

    try:
        tree = lxml_html.fromstring(html_content)
    except Exception:
        return ""

    for tag in NOISE_TAGS:
        for element in tree.xpath(f"//{tag}"):
            parent = element.getparent()
            if parent is not None:
                parent.remove(element)

    containers = tree.xpath("//article") or tree.xpath("//main") or tree.xpath("//body")
    root = containers[0] if containers else tree

    blocks = []
    seen_blocks: set[str] = set()

    for node in root.xpath(".//h1 | .//h2 | .//h3 | .//p | .//li"):
        text = " ".join("".join(node.itertext()).split())
        if len(text) < 30:
            continue
        lowered = text.lower()
        if any(phrase in lowered for phrase in BOILERPLATE_PHRASES):
            continue
        if text not in seen_blocks:
            seen_blocks.add(text)
            blocks.append(text)

    if not blocks:
        fallback = " ".join("".join(root.itertext()).split())
        return sanitize_untrusted_text(fallback)

    return sanitize_untrusted_text("\n".join(blocks))


def select_relevant_excerpts(
    text: str,
    query: str,
    max_chars: int = 900,
) -> str:
    """
    Select the most query-relevant passages from extracted page text
    within a compact character budget for local LLM context limits.
    """

    if not text:
        return ""

    if len(text) <= max_chars:
        return text

    keywords = {
        word.lower()
        for word in re.findall(r"[a-zA-Z0-9]{3,}", query)
    }

    paragraphs = [p.strip() for p in text.splitlines() if p.strip()]
    if not paragraphs:
        return text[:max_chars]

    scored: list[tuple[float, int, str]] = []
    for index, para in enumerate(paragraphs):
        para_words = set(re.findall(r"[a-zA-Z0-9]{3,}", para.lower()))
        overlap = len(keywords & para_words) if keywords else 0
        # Slight preference for earlier substantive paragraphs on ties
        length_bonus = min(len(para), 300) / 300.0
        position_bonus = max(0.0, 1.0 - index * 0.05)
        score = overlap * 3.0 + length_bonus + position_bonus
        scored.append((score, index, para))

    scored.sort(key=lambda item: (-item[0], item[1]))

    chosen: list[tuple[int, str]] = []
    total_chars = 0

    for _, index, para in scored:
        addition = len(para) + (1 if chosen else 0)
        if total_chars + addition > max_chars:
            if not chosen:
                chosen.append((index, para[:max_chars]))
            continue
        chosen.append((index, para))
        total_chars += addition
        if total_chars >= max_chars * 0.9:
            break

    chosen.sort(key=lambda item: item[0])
    return "\n".join(para for _, para in chosen)


def _fetch_single_source(
    source: dict,
    timeout: float = 6.0,
    max_chars: int = 650,
    max_bytes: int = 500_000,
) -> dict:
    """
    Fetch one source URL and enrich it with extracted page excerpts,
    falling back gracefully to the original search snippet on failure.
    """

    enriched = dict(source)
    snippet = sanitize_untrusted_text((source.get("content") or "").strip())
    enriched["content"] = snippet
    enriched["snippet"] = snippet
    url = (source.get("url") or "").strip()

    if not is_safe_fetch_url(url):
        enriched["extraction_status"] = "snippet_fallback"
        return enriched

    try:
        with httpx.Client(
            timeout=timeout,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        ) as client:
            response = client.get(url)

        if response.status_code != 200:
            enriched["extraction_status"] = "snippet_fallback"
            return enriched

        content_type = response.headers.get("content-type", "").lower()
        if content_type and not any(
            allowed in content_type
            for allowed in ("text/html", "application/xhtml+xml", "text/plain")
        ):
            enriched["extraction_status"] = "snippet_fallback"
            return enriched

        raw_text = response.text[:max_bytes]
        if "text/plain" in content_type:
            cleaned = sanitize_untrusted_text(raw_text)
        else:
            cleaned = extract_clean_text(raw_text)

        excerpt = select_relevant_excerpts(
            cleaned,
            query=source.get("query", ""),
            max_chars=max_chars,
        )

        if len(excerpt) >= 150 or len(excerpt) > len(snippet):
            enriched["content"] = excerpt
            enriched["extraction_status"] = "extracted"
            return enriched

    except Exception:
        pass

    enriched["extraction_status"] = "snippet_fallback"
    return enriched


def enrich_sources_with_content(
    sources: list[dict],
    max_workers: int = 4,
    timeout: float = 6.0,
    max_chars: int = 650,
) -> list[dict]:
    """
    Concurrently fetch and extract relevant article excerpts for retrieved sources.
    """

    if not sources:
        return []

    worker_count = max(1, min(max_workers, len(sources)))

    with ThreadPoolExecutor(max_workers=worker_count) as executor:
        enriched = list(
            executor.map(
                lambda src: _fetch_single_source(
                    src,
                    timeout=timeout,
                    max_chars=max_chars,
                ),
                sources,
            )
        )

    extracted_count = sum(
        1 for item in enriched
        if item.get("extraction_status") == "extracted"
    )
    print(
        f"[Extractor] Extracted full-page content for {extracted_count}/{len(enriched)} sources",
        flush=True,
    )

    return enriched
