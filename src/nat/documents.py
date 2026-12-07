"""Source identity, text blocks, and coordinates shared by all readers."""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Block:
    number: int
    text: str
    section: tuple[str, ...]
    location: dict[str, int]


@dataclass(frozen=True)
class Document:
    source_id: str
    source_type: str
    name: str
    content_hash: str
    blocks: Iterable[Block]


def source_id(path: Path, root: Path) -> str:
    return path.resolve(strict=True).relative_to(root.resolve(strict=True)).as_posix()
