"""Read one local source. Each PDF worker exits after at most 32 pages."""

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

from .documents import Block, Document, source_id
from .pdf import convert_pdf


def markdown(path):
    lines = []
    start = 1
    fence = ""
    with path.open(encoding="utf-8-sig") as stream:
        for number, raw in enumerate(stream, 1):
            line = raw.rstrip("\r\n")
            heading = re.match(r"^ {0,3}(#{1,6})(?:\s+|$)", line) if not fence else None
            if lines and (heading or (not line.strip() and not fence)):
                yield (
                    "\n".join(lines),
                    {"line_start": start, "line_end": number - 1},
                    0,
                    "",
                )
                lines = []
            if heading:
                title = re.sub(r"\s+#+\s*$", "", line[heading.end() :]).strip()
                yield (
                    line,
                    {"line_start": number, "line_end": number},
                    len(heading[1]),
                    title,
                )
            elif line.strip() or fence:
                if not lines:
                    start = number
                lines.append(line)
            marker = re.match(r"^ {0,3}(`{3,}|~{3,})(.*)$", line)
            if marker:
                if not fence:
                    fence = marker[1]
                elif marker[1].startswith(fence) and not marker[2].strip():
                    fence = ""
    if lines:
        yield "\n".join(lines), {"line_start": start, "line_end": number}, 0, ""


def docx_rows(path):
    from docling.datamodel.base_models import ConversionStatus, InputFormat
    from docling.document_converter import DocumentConverter
    from docx import Document as WordDocument

    result = DocumentConverter(allowed_formats=[InputFormat.DOCX]).convert(path)
    if result.status != ConversionStatus.SUCCESS:
        raise ValueError(f"{path}: {result.status}")

    # Align split formatting runs to original body paragraphs, counting empty ones.
    def body_items():
        for item, _ in result.document.iterate_items():
            if item.label == "table":
                print(f"{path.name}: bỏ qua bảng DOCX.", file=sys.stderr)
            if getattr(item, "text", "").strip():
                yield item

    items = body_items()
    for number, para in enumerate(WordDocument(path).paragraphs, 1):
        raw = para.text
        remaining = "".join(raw.split())
        if not remaining:
            continue
        level = 0
        while remaining:
            item = next(items, None)
            part = "".join(item.text.split()) if item else ""
            if not part or not remaining.startswith(part):
                raise ValueError(f"{path}: không đối chiếu được đoạn DOCX {number}")
            level = heading_level(item) or level
            remaining = remaining[len(part) :]
        yield raw, {"paragraph": number}, level, raw
    if next(items, None) is not None:
        raise ValueError(f"{path}: còn nội dung DOCX chưa xác định được vị trí")


def heading_level(item):
    if item.label == "title":
        return 1
    if item.label == "section_header":
        return max(1, item.level)
    return 0


def pdf_worker(path, artifacts, first, last):
    result = convert_pdf(path, artifacts, (first, last))
    seen = set()
    for item, _ in result.document.iterate_items():
        text = getattr(item, "text", "")
        if not text.strip():
            continue
        if not item.prov:
            raise ValueError(f"{path}: thiếu vị trí trang cho block văn bản.")
        for prov in item.prov:
            start, end = prov.charspan
            part = text[start:end] if len(item.prov) > 1 else text
            if not first <= prov.page_no <= last:
                raise ValueError("Docling trả về vị trí ngoài dải trang.")
            if part.strip():
                seen.add(prov.page_no)
                print(
                    json.dumps(
                        [part, {"page": prov.page_no}, heading_level(item), part],
                        ensure_ascii=False,
                    )
                )
    for page in sorted(set(range(first, last + 1)) - seen):
        print(f"{path.name}: trang {page} không có block văn bản.", file=sys.stderr)


def pdf_rows(path, artifacts, pages):
    info = subprocess.check_output(
        ["pdfinfo", path], env={**os.environ, "LC_ALL": "C"}, text=True
    )
    count = int(re.search(r"^Pages:\s+(\d+)", info, re.MULTILINE)[1])
    first, last = pages or (1, count)
    if not 1 <= first <= last <= count:
        raise ValueError(f"Dải trang phải nằm trong 1–{count}.")
    for start in range(first, last + 1, 32):
        with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as spool:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "src.nat.readers",
                    str(path.resolve()),
                    str(artifacts.resolve()),
                    str(start),
                    str(min(start + 31, last)),
                ],
                cwd=Path(__file__).resolve().parents[2],
                stdout=spool,
                check=True,
            )
            spool.seek(0)
            for line in spool:
                yield json.loads(line)


def read_document(path, root, artifacts=Path("data/models/docling"), pages=None):
    identity = source_id(path, root)
    fmt = path.suffix.lower()[1:]
    if pages and fmt != "pdf":
        raise ValueError("Dải trang chỉ áp dụng cho PDF.")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if fmt == "md":
        rows = markdown(path)
    elif fmt == "docx":
        rows = docx_rows(path)
    elif fmt == "pdf":
        rows = pdf_rows(path, artifacts, pages)
    else:
        raise ValueError(f"Định dạng chưa hỗ trợ: {fmt}")

    def blocks():
        headings = []
        number = 0
        for number, (text, location, level, title) in enumerate(rows, 1):
            if level:
                while headings and headings[-1][0] >= level:
                    headings.pop()
                headings.append((level, title))
            yield Block(number, text, tuple(value for _, value in headings), location)
        if not number:
            raise ValueError(f"{path}: không có văn bản ở phạm vi đã đọc.")

    return Document(identity, fmt, path.name, digest, blocks())


if __name__ == "__main__":
    pdf_worker(Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]))
