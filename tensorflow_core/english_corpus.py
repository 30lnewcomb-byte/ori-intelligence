"""Carefully sourced English continuation corpus for Ori.

The source books are hosted by Standard Ebooks. The downloader checks each
book's EPUB metadata for both a U.S. public-domain statement and the project's
CC0 dedication before including text. No model-generated text is used here.
"""
from __future__ import annotations

from io import BytesIO
import posixpath
import re
import zipfile
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET


OPF_NS = "http://www.idpf.org/2007/opf"
DC_NS = "http://purl.org/dc/elements/1.1/"
XHTML_NS = "http://www.w3.org/1999/xhtml"

# These are separate works from the eight books used by the original
# bootstrap corpus. Each repository is an individual, human-proofread book.
STANDARD_EBOOK_REPOS = (
    ("charles-dickens_a-christmas-carol", "A Christmas Carol"),
    ("jack-london_the-call-of-the-wild", "The Call of the Wild"),
    ("h-g-wells_the-time-machine", "The Time Machine"),
    ("robert-louis-stevenson_treasure-island", "Treasure Island"),
    ("oscar-wilde_the-picture-of-dorian-gray", "The Picture of Dorian Gray"),
    ("bram-stoker_dracula", "Dracula"),
    ("edgar-rice-burroughs_tarzan-of-the-apes", "Tarzan of the Apes"),
)

_SKIP_FILE_MARKERS = (
    "titlepage", "imprint", "colophon", "uncopyright", "dedication",
    "acknowledgment", "acknowledgement", "foreword", "preface", "epigraph",
    "afterword", "appendix", "glossary", "bibliography", "endnote",
    "footnote", "index", "toc", "license", "copyright",
)


def _download_bytes(url: str, timeout: int = 30) -> bytes:
    request = Request(
        url,
        headers={"User-Agent": "Ori-Training-Corpus/0.5 (public-domain text loader)"},
    )
    with urlopen(request, timeout=timeout) as response:
        payload = response.read()
    if not payload:
        raise ValueError(f"Empty response from {url}")
    return payload


def _should_skip_href(href: str) -> bool:
    filename = posixpath.basename(href).casefold()
    return any(marker in filename for marker in _SKIP_FILE_MARKERS)


def extract_spine_hrefs(package_xml: bytes) -> list[str]:
    """Return body-text XHTML paths in EPUB reading order after rights checks."""
    root = ET.fromstring(package_xml)
    rights_nodes = root.findall(f".//{{{DC_NS}}}rights")
    rights_text = " ".join(" ".join(node.itertext()) for node in rights_nodes).casefold()
    if "public domain" not in rights_text or "cc0" not in rights_text:
        raise ValueError("Book metadata does not confirm public-domain text and CC0 contributions.")

    manifest = root.find(f".//{{{OPF_NS}}}manifest")
    spine = root.find(f".//{{{OPF_NS}}}spine")
    if manifest is None or spine is None:
        raise ValueError("Book package is missing its manifest or spine.")

    items: dict[str, str] = {}
    for item in manifest.findall(f"{{{OPF_NS}}}item"):
        if item.attrib.get("media-type") != "application/xhtml+xml":
            continue
        item_id = item.attrib.get("id", "")
        href = item.attrib.get("href", "")
        if item_id and href and not href.startswith(("/", "http://", "https://")):
            items[item_id] = href

    ordered: list[str] = []
    for itemref in spine.findall(f"{{{OPF_NS}}}itemref"):
        href = items.get(itemref.attrib.get("idref", ""))
        if not href or _should_skip_href(href):
            continue
        normalized = posixpath.normpath(href)
        if normalized.startswith("../") or normalized == "..":
            continue
        if normalized not in ordered:
            ordered.append(normalized)

    if not ordered:
        raise ValueError("No eligible body-text XHTML files were found in the book spine.")
    return ordered


def extract_xhtml_paragraphs(xhtml: bytes) -> list[str]:
    """Convert an XHTML chapter into clean paragraph and heading strings."""
    root = ET.fromstring(xhtml)
    body = root.find(f".//{{{XHTML_NS}}}body")
    if body is None:
        body = root

    paragraphs: list[str] = []
    for element in body.iter():
        local_name = element.tag.rsplit("}", 1)[-1].casefold()
        if local_name not in {"p", "h1", "h2", "h3", "h4", "h5", "h6"}:
            continue
        value = re.sub(r"\s+", " ", " ".join(element.itertext())).strip()
        if 40 <= len(value) <= 4000:
            paragraphs.append(value)
    return paragraphs


def _load_one_book(repo: str, title: str, char_limit: int) -> list[str]:
    archive_url = f"https://codeload.github.com/standardebooks/{repo}/zip/refs/heads/master"
    payload = _download_bytes(archive_url)
    with zipfile.ZipFile(BytesIO(payload)) as archive:
        names = archive.namelist()
        opf_candidates = [
            name for name in names
            if name.endswith("/src/epub/content.opf") or name == "src/epub/content.opf"
        ]
        if len(opf_candidates) != 1:
            raise ValueError(f"{title}: expected one EPUB package file, found {len(opf_candidates)}.")
        opf_path = opf_candidates[0]
        package_dir = posixpath.dirname(opf_path)
        hrefs = extract_spine_hrefs(archive.read(opf_path))

        seen: set[str] = set()
        paragraphs: list[str] = []
        used = 0
        for href in hrefs:
            if used >= char_limit:
                break
            entry = posixpath.normpath(posixpath.join(package_dir, href))
            if not entry.startswith(package_dir.rstrip("/") + "/"):
                continue
            try:
                chapter_bytes = archive.read(entry)
            except KeyError:
                continue
            for paragraph in extract_xhtml_paragraphs(chapter_bytes):
                normalized = " ".join(paragraph.split())
                key = normalized.casefold()
                if not normalized or key in seen:
                    continue
                seen.add(key)
                remaining = char_limit - used
                if len(normalized) > remaining:
                    normalized = normalized[:remaining].rsplit(" ", 1)[0]
                if len(normalized) < 40:
                    break
                paragraphs.append(normalized)
                used += len(normalized)
                if used >= char_limit:
                    break
        if used < 10_000:
            raise ValueError(f"{title}: only {used:,} usable text characters were recovered.")
        print(f"Standard Ebooks source loaded: {title} ({used:,} characters).")
        return paragraphs


def download_standard_ebook_corpus(max_chars: int = 500_000) -> list[str]:
    """Download a bounded mix of public-domain English prose from Standard Ebooks.

    One archive is downloaded at a time. Individual source failures are logged
    and skipped; at least three separately validated books must be available.
    """
    if max_chars < 50_000:
        raise ValueError("max_chars must be at least 50000.")

    per_book_limit = max(20_000, max_chars // len(STANDARD_EBOOK_REPOS))
    all_paragraphs: list[str] = []
    seen: set[str] = set()
    total_chars = 0
    loaded_books = 0

    for repo, title in STANDARD_EBOOK_REPOS:
        if total_chars >= max_chars:
            break
        try:
            book_paragraphs = _load_one_book(
                repo,
                title,
                min(per_book_limit, max_chars - total_chars),
            )
        except Exception as exc:
            print(f"Standard Ebooks source skipped ({title}): {exc}")
            continue

        added_from_book = 0
        for paragraph in book_paragraphs:
            if total_chars >= max_chars:
                break
            key = " ".join(paragraph.split()).casefold()
            if key in seen:
                continue
            remaining = max_chars - total_chars
            value = paragraph if len(paragraph) <= remaining else paragraph[:remaining].rsplit(" ", 1)[0]
            if len(value) < 40:
                break
            seen.add(key)
            all_paragraphs.append(value)
            total_chars += len(value)
            added_from_book += len(value)
        if added_from_book:
            loaded_books += 1

    if loaded_books < 3 or not all_paragraphs:
        raise RuntimeError(
            f"Only {loaded_books} Standard Ebooks sources loaded; at least three are required."
        )

    print(
        f"English continuation corpus: {loaded_books} books, "
        f"{len(all_paragraphs)} passages, {total_chars:,} characters."
    )
    return all_paragraphs


def download_public_domain_english(max_chars: int = 1_000_000) -> list[str]:
    """Compatibility wrapper used by the from-scratch trainer."""
    return download_standard_ebook_corpus(max_chars=max_chars)
