from collections import defaultdict
from pathlib import Path

import pytest
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel

from nat.chunking import chunk_document, load_tokenizer
from nat.documents import Block, Document
from nat.readers import read_document

FIXTURES = Path(__file__).parent / "fixtures"


def read(name, **kwargs):
    return read_document(FIXTURES / name, FIXTURES, **kwargs)


def test_markdown_source_lines_and_fences():
    doc = read("handbook.md")
    blocks = list(doc.blocks)
    assert doc.source_id == "handbook.md"
    lines = (FIXTURES / doc.name).read_text().splitlines()
    for block in blocks:
        loc = block.location
        assert block.text == "\n".join(lines[loc["line_start"] - 1 : loc["line_end"]])
    assert blocks[0].text == "# Sổ tay"
    assert blocks[3].location == {"line_start": 7, "line_end": 8}
    assert blocks[-2].text.startswith("~~~text\n#")
    assert blocks[-1].section == ("Sổ tay", "Schedule")
    assert blocks[-1].text == "Kết thúc ở đây."


def test_docx_original_paragraph_numbers_and_styles():
    blocks = list(read("handbook.docx").blocks)
    assert [b.location["paragraph"] for b in blocks] == [1, 3, 4, 5, 6]
    assert [b.text for b in blocks] == [
        "Sổ tay",
        "Mở đầu bằng tiếng Việt.",
        "Schedule",
        "The review is on Friday.",
        "Kết thúc ở đây.",
    ]
    assert blocks[-1].section == ("Sổ tay", "Schedule")


@pytest.mark.skipif(
    not Path("data/models/docling").exists(), reason="local Docling layout required"
)
def test_pdf_original_pages():
    blocks = list(read("handbook.pdf").blocks)
    assert [(b.location["page"], b.text) for b in blocks] == [
        (1, "Mở đầu bằng tiếng Việt."),
        (2, "The review is on Friday."),
        (3, "Kết thúc ở đây."),
    ]


def check_chunks(tokenizer):
    blocks = [
        Block(1, "# Sổ tay", ("Sổ tay",), {"line_start": 1, "line_end": 1}),
        Block(
            2,
            "Thử tiếng Việt. " * 150 + "漢字🙂" * 350,
            ("Sổ tay",),
            {"line_start": 3, "line_end": 3},
        ),
        Block(3, "Kết thúc", ("End",), {"line_start": 5, "line_end": 5}),
    ]
    doc = Document("test.md", "md", "test.md", "abc", blocks)
    chunks = list(chunk_document(doc, tokenizer))
    assert len(chunks) > 3
    assert len({c.chunk_id for c in chunks}) == len(chunks)
    offsets = defaultdict(int)
    for c in chunks:
        assert (
            0
            < c.token_count
            == len(tokenizer.encode(c.text, add_special_tokens=False).ids)
            <= 400
        )
        pieces = []
        for s in c.spans:
            b = blocks[s.block - 1]
            assert b.section == c.section and b.location == s.location
            assert s.start == offsets[s.block]
            offsets[s.block] = s.end
            pieces.append(b.text[s.start : s.end])
        assert c.text == "\n\n".join(pieces)
    assert offsets == {b.number: len(b.text) for b in blocks}


def test_chunk_boundaries_without_model_download():
    tokenizer = Tokenizer(
        BPE(vocab={ch: i for i, ch in enumerate(ByteLevel.alphabet())}, merges=[])
    )
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
    check_chunks(tokenizer)


@pytest.mark.skipif(
    not Path("data/models/qwen/tokenizer.json").is_file(),
    reason="local Qwen tokenizer required",
)
def test_real_qwen_boundaries():
    check_chunks(load_tokenizer())
