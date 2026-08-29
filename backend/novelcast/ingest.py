from __future__ import annotations

import hashlib
import io
import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5

from bs4 import BeautifulSoup
from charset_normalizer import from_bytes
from docx import Document
from ebooklib import ITEM_DOCUMENT, epub
from pypdf import PdfReader
from striprtf.striprtf import rtf_to_text

from .schemas import Chapter, SourceRef

SUPPORTED_EXTENSIONS = {
    ".txt",
    ".md",
    ".markdown",
    ".epub",
    ".docx",
    ".pdf",
    ".html",
    ".htm",
    ".rtf",
}

HEADING_PATTERNS = [
    re.compile(r"^\s*第[零〇一二两三四五六七八九十百千万0-9]+[章节卷回部篇]\s*[^\n]{0,80}$"),
    re.compile(r"^\s*[\[［【][0-9]{1,6}[\]］】]\s*[^\n]{1,80}$"),
    re.compile(r"^\s*(?:chapter|part|book)\s+[0-9ivxlcdm]+(?:\s*[:：.\-—]\s*|\s+).{0,80}$", re.I),
    re.compile(r"^\s*#{1,3}\s+.{1,100}$"),
]


@dataclass(slots=True)
class ParsedSource:
    title: str
    text: str
    source_label: str
    warnings: list[str]


class UnsupportedSourceError(ValueError):
    pass


def _decode(data: bytes) -> str:
    best = from_bytes(data).best()
    if best is None:
        return data.decode("utf-8", errors="replace")
    return str(best)


def _html_text(data: bytes) -> str:
    soup = BeautifulSoup(_decode(data), "html.parser")
    for element in soup(["script", "style", "nav"]):
        element.decompose()
    return soup.get_text("\n")


def _docx_text(stream: io.BytesIO) -> str:
    document = Document(stream)
    return "\n\n".join(p.text.strip() for p in document.paragraphs if p.text.strip())


def _pdf_text(stream: io.BytesIO) -> tuple[str, list[str]]:
    reader = PdfReader(stream)
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    text = "\n\n".join(page for page in pages if page)
    warnings: list[str] = []
    if len(text) < max(50, len(reader.pages) * 20):
        warnings.append("PDF 可提取文本过少；如为扫描件，请安装 Tesseract OCR。")
    return text, warnings


def _read_file(path: Path) -> ParsedSource:
    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        raise UnsupportedSourceError(f"Unsupported source format: {suffix}")
    if suffix == ".epub":
        book = epub.read_epub(str(path), options={"ignore_ncx": True})
        chunks: list[str] = []
        for item in book.get_items_of_type(ITEM_DOCUMENT):
            text = BeautifulSoup(item.get_content(), "html.parser").get_text("\n")
            if text.strip():
                chunks.append(text.strip())
        title = (
            str(book.get_metadata("DC", "title")[0][0])
            if book.get_metadata("DC", "title")
            else path.stem
        )
        return ParsedSource(
            title=title, text="\n\n".join(chunks), source_label=path.name, warnings=[]
        )

    data = path.read_bytes()
    warnings: list[str] = []
    if suffix in {".txt", ".md", ".markdown"}:
        text = _decode(data)
    elif suffix in {".html", ".htm"}:
        text = _html_text(data)
    elif suffix == ".docx":
        text = _docx_text(io.BytesIO(data))
    elif suffix == ".pdf":
        text, warnings = _pdf_text(io.BytesIO(data))
    elif suffix == ".rtf":
        text = rtf_to_text(_decode(data))
    else:  # pragma: no cover - guarded by supported extensions
        raise UnsupportedSourceError(suffix)
    return ParsedSource(path.stem, text, path.name, warnings)


def _read_zip(path: Path) -> ParsedSource:
    chunks: list[str] = []
    warnings: list[str] = []
    with zipfile.ZipFile(path) as archive:
        members = sorted(
            (
                item
                for item in archive.infolist()
                if not item.is_dir()
                and Path(item.filename).suffix.lower() in SUPPORTED_EXTENSIONS - {".epub"}
                and "__MACOSX" not in Path(item.filename).parts
            ),
            key=lambda item: item.filename.casefold(),
        )
        if not members:
            raise UnsupportedSourceError("ZIP 中没有受支持的文本文件")
        for member in members:
            suffix = Path(member.filename).suffix.lower()
            data = archive.read(member)
            if suffix in {".txt", ".md", ".markdown"}:
                text = _decode(data)
            elif suffix in {".html", ".htm"}:
                text = _html_text(data)
            elif suffix == ".docx":
                text = _docx_text(io.BytesIO(data))
            elif suffix == ".pdf":
                text, pdf_warnings = _pdf_text(io.BytesIO(data))
                warnings.extend(f"{member.filename}: {warning}" for warning in pdf_warnings)
            elif suffix == ".rtf":
                text = rtf_to_text(_decode(data))
            else:
                continue
            chunks.append(f"# {Path(member.filename).stem}\n\n{text.strip()}")
    return ParsedSource(path.stem, "\n\n".join(chunks), path.name, warnings)


def read_source(path: Path) -> ParsedSource:
    path = path.expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(path)
    if path.is_dir():
        files = sorted(
            (item for item in path.rglob("*") if item.suffix.lower() in SUPPORTED_EXTENSIONS),
            key=lambda item: str(item.relative_to(path)).casefold(),
        )
        if not files:
            raise UnsupportedSourceError("章节文件夹中没有受支持的文件")
        chunks: list[str] = []
        warnings: list[str] = []
        for file_path in files:
            parsed = _read_file(file_path)
            chunks.append(f"# {parsed.title}\n\n{parsed.text.strip()}")
            warnings.extend(f"{file_path.name}: {warning}" for warning in parsed.warnings)
        return ParsedSource(path.name, "\n\n".join(chunks), path.name, warnings)
    if path.suffix.lower() == ".zip":
        return _read_zip(path)
    if path.suffix.lower() in {".mobi", ".azw3"}:
        raise UnsupportedSourceError("MOBI/AZW3 需要由已安装的 Calibre 转换为 EPUB 后导入")
    return _read_file(path)


def _is_heading(line: str) -> bool:
    if line.startswith("\u3000"):
        return False
    candidate = line.strip()
    if not candidate or len(candidate) > 110:
        return False
    return any(pattern.match(candidate) for pattern in HEADING_PATTERNS)


def _clean_heading(line: str) -> str:
    cleaned = re.sub(r"^\s*#{1,3}\s*", "", line).strip()
    return re.sub(r"^[\[［【][0-9]{1,6}[\]］】]\s*", "", cleaned).strip()


def _is_plain_heading(line: str, next_nonempty: str | None) -> bool:
    """Recognize chapter names in exports that indent prose but not headings."""
    candidate = line.rstrip("\r\n")
    stripped = candidate.strip()
    if candidate != stripped or not next_nonempty or len(stripped) > 60:
        return False
    if not next_nonempty.startswith((" ", "\t", "\u3000")):
        return False
    if stripped.startswith(("作者：", "作者:", "简介：", "简介:", "🔖", "🏷️", "📖")):
        return False
    if stripped.endswith(("。", "！", "？", "；", "，", ".", "!", "?", ",", "…")):
        return False
    return not any(mark in stripped for mark in ("“", "”", "：", ":"))


def split_chapters(
    text: str,
    *,
    project_id: str,
    source_label: str,
    fallback_title: str,
) -> list[Chapter]:
    normalized = text.replace("\r\n", "\n").replace("\r", "\n").lstrip("\ufeff")
    lines = normalized.splitlines(keepends=True)
    boundaries: list[tuple[int, str]] = []
    offset = 0
    for index, line in enumerate(lines):
        next_nonempty = next(
            (candidate for candidate in lines[index + 1 :] if candidate.strip()), None
        )
        if _is_heading(line) or _is_plain_heading(line, next_nonempty):
            boundaries.append((offset, _clean_heading(line)))
        offset += len(line)

    # A lone Markdown document title is not a chapter boundary.
    if len(boundaries) <= 1:
        boundaries = [(0, fallback_title)]
    elif boundaries[0][0] > 0 and normalized[: boundaries[0][0]].strip():
        preface = normalized[: boundaries[0][0]].strip()
        if not (len(preface) < 3_000 and re.search(r"(?:^|\n)\s*(?:作者|简介)[:：]", preface)):
            boundaries.insert(0, (0, "序章"))

    chapters: list[Chapter] = []
    for index, (start, title) in enumerate(boundaries):
        end = boundaries[index + 1][0] if index + 1 < len(boundaries) else len(normalized)
        chapter_text = normalized[start:end].strip()
        if not chapter_text:
            continue
        ordinal = len(chapters) + 1
        chapter_id = str(uuid5(NAMESPACE_URL, f"novelcast:{project_id}:chapter:{ordinal}:{title}"))
        refs = make_source_refs(
            chapter_text,
            chapter_id=chapter_id,
            source_label=source_label,
        )
        chapters.append(
            Chapter(
                id=chapter_id,
                ordinal=ordinal,
                title=title or f"第 {ordinal} 章",
                source_text=chapter_text,
                source_refs=refs,
            )
        )
    if not chapters:
        raise ValueError("导入内容为空，无法创建章节")
    return chapters


def make_source_refs(text: str, *, chapter_id: str, source_label: str) -> list[SourceRef]:
    refs: list[SourceRef] = []
    pattern = re.compile(r"\S(?:.*?\S)?(?=\n\s*\n|\Z)", re.S)
    for match in pattern.finditer(text):
        paragraph = re.sub(r"\s+", " ", match.group(0)).strip()
        if not paragraph:
            continue
        chunks = [paragraph[i : i + 1600] for i in range(0, len(paragraph), 1600)]
        consumed = 0
        for chunk in chunks:
            ordinal = len(refs) + 1
            start = match.start() + consumed
            end = start + len(chunk)
            digest = hashlib.sha256(f"{chapter_id}:{ordinal}:{chunk}".encode()).hexdigest()[:20]
            refs.append(
                SourceRef(
                    id=f"src_{digest}",
                    chapter_id=chapter_id,
                    ordinal=ordinal,
                    text=chunk,
                    source_file=source_label,
                    start_offset=start,
                    end_offset=end,
                )
            )
            consumed += len(chunk)
    return refs


def preserve_source(path: Path, project_dir: Path) -> Path:
    sources_dir = project_dir / "sources"
    sources_dir.mkdir(parents=True, exist_ok=True)
    resolved = path.expanduser().resolve()
    destination = sources_dir / resolved.name
    if resolved.is_dir():
        destination.mkdir(exist_ok=True)
        for file_path in resolved.rglob("*"):
            if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                relative = file_path.relative_to(resolved)
                target = destination / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(file_path, target)
    else:
        shutil.copy2(resolved, destination)
    return destination
