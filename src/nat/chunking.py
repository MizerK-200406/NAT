"""Build non-overlapping chunks using offsets into the extracted text."""

import re
from dataclasses import dataclass
from pathlib import Path

from tokenizers import Tokenizer

from .documents import Document


def load_tokenizer(path=Path("data/models/qwen/tokenizer.json")):
    if not path.is_file():
        raise FileNotFoundError(f"Thiếu tokenizer Qwen local: {path}")
    tokenizer = Tokenizer.from_file(str(path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    return tokenizer


@dataclass(frozen=True)
class Span:
    block: int
    start: int
    end: int
    location: dict[str, int]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    text: str
    token_count: int
    section: tuple[str, ...]
    spans: tuple[Span, ...]


def split_block(text, tokenizer, limit):
    # Encode bounded windows. Offsets are character offsets even for Vietnamese.
    start = 0
    while start < len(text):
        window = text[start : start + limit * 8]
        encoding = tokenizer.encode(window, add_special_tokens=False)
        end = len(window)
        if len(encoding.ids) > limit:
            end = max(1, encoding.offsets[limit - 1][1])
        if start + end < len(text):
            sentences = list(re.finditer(r'[.!?…](?:["”’)]*)\s+|\n+', window[:end]))
            if sentences:
                end = sentences[-1].end()
            else:
                words = list(re.finditer(r"\s+", window[:end]))
                if words:
                    end = words[-1].end()
        # Byte-level tokens can share a character offset, so verify the slice.
        while (
            end
            and len(tokenizer.encode(window[:end], add_special_tokens=False).ids)
            > limit
        ):
            end -= 1
        if not end:
            raise ValueError("Một ký tự đã vượt ngân sách token.")
        yield start, start + end
        start += end


def chunk_document(document: Document, tokenizer, limit=400):
    if limit <= 0:
        raise ValueError("Ngân sách token phải dương.")
    spans = []
    text = ""
    section = ()
    count = 0
    ordinal = 1

    def emit():
        return Chunk(
            f"{document.source_id}@{document.content_hash}#{ordinal}",
            text,
            count,
            section,
            tuple(spans),
        )

    for block in document.blocks:
        for start, end in split_block(block.text, tokenizer, limit):
            part = block.text[start:end]
            separator = "\n\n" if spans and spans[-1].block != block.number else ""
            candidate = text + separator + part
            size = len(tokenizer.encode(candidate, add_special_tokens=False).ids)
            if spans and (block.section != section or size > limit):
                yield emit()
                ordinal += 1
                spans = []
                candidate = part
                size = len(tokenizer.encode(part, add_special_tokens=False).ids)
            section = block.section
            spans.append(Span(block.number, start, end, block.location))
            text, count = candidate, size
    if spans:
        yield emit()
