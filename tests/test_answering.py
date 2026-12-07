from pathlib import Path

import pytest

from nat import answering
from nat.chunking import load_tokenizer


@pytest.mark.skipif(
    not Path("data/models/qwen/tokenizer.json").is_file(),
    reason="local Qwen tokenizer required",
)
def test_prompt_fits_and_numbers_only_attached_sources():
    hits = [{"text": "Nguồn A."}, {"text": "Nội dung dài " * 3000}]
    request, picked, estimate = answering.prepare(
        "Tài liệu nói gì?", hits, load_tokenizer()
    )
    assert picked == hits[:1]
    assert estimate + 384 <= 4096
    assert request["think"] is False
    assert "[2]" not in request["messages"][1]["content"]


@pytest.mark.parametrize(
    ("text", "ids"),
    [
        ("Nguồn [2].", [2]),
        ("Nguồn [1] và [5].", []),
        ("Thiếu trích dẫn.", []),
        (answering.MISSING, []),
    ],
)
def test_resolve_only_real_citations(monkeypatch, text, ids):
    monkeypatch.setattr(
        answering, "ollama_api", lambda *_: {"done": True, "message": {"content": text}}
    )
    hits = [{"chunk_id": "a"}, {"chunk_id": "b"}]
    outcome = answering.answer({}, hits)
    assert [s["id"] for s in outcome["citations"]] == ids
    assert outcome["answer"] == (text if ids else answering.MISSING)


def test_index_in_small_batches_after_parse(tmp_path, monkeypatch):
    from nat import indexing

    if not Path("data/models/qwen/tokenizer.json").is_file():
        pytest.skip("local Qwen tokenizer required")
    file = tmp_path / "sample.md"
    file.write_text("\n".join(f"# Mục {n}\nBằng chứng." for n in range(9)))
    events = []
    monkeypatch.setattr(indexing, "release_models", lambda: events.append("release"))
    monkeypatch.setattr(indexing, "check_local_model", lambda _: None)

    def embed(texts):
        events.append(len(texts))
        return [[0.0] * 1024 for _ in texts]

    monkeypatch.setattr(indexing, "embed", embed)

    from contextlib import nullcontext

    monkeypatch.setattr(
        indexing,
        "ollama_api",
        lambda _: {"models": [{"name": "bge-m3", "digest": "test"}]},
    )

    class Store:
        writer = staticmethod(nullcontext)

        def metadata(self, identity):
            return {}

        def write_batches(self, batches, *, replace):
            rows = [row for batch in batches for row in batch]
            assert all(r["source_id"] == "sample.md" and r["spans"] for r in rows)
            return len(rows)

    assert (
        indexing.index_file(
            file,
            tmp_path,
            Store(),
            Path("data/models/docling"),
            Path("data/models/qwen/tokenizer.json"),
        )
        == 9
    )
    assert events == ["release", 4, 4, 1, "release"]


@pytest.mark.skipif(
    not Path("data/models/qwen/tokenizer.json").is_file(),
    reason="local Qwen tokenizer required",
)
def test_index_skip_and_model_digest_change(tmp_path, monkeypatch):
    from nat import indexing
    from nat.store import Store

    file = tmp_path / "source.md"
    file.write_text("Dữ kiện.")
    store = Store(tmp_path / "index")
    args = (file, tmp_path, store, tmp_path, Path("data/models/qwen/tokenizer.json"))
    model = {"name": "bge-m3:latest", "digest": "one"}
    monkeypatch.setattr(indexing, "check_local_model", lambda _: None)
    monkeypatch.setattr(indexing, "release_models", lambda: None)
    monkeypatch.setattr(indexing, "ollama_api", lambda _: {"models": [model]})
    calls = []

    def embed(texts):
        calls.append(texts)
        return [[1.0] * 1024 for _ in texts]

    monkeypatch.setattr(indexing, "embed", embed)
    assert indexing.index_file(*args) == 1
    assert indexing.index_file(*args) == 0
    assert len(calls) == 1
    model["digest"] = "two"
    assert indexing.index_file(*args) == 1
    assert len(calls) == 2
    assert store.db.open_table("chunks").count_rows() == 1
    assert store.metadata(file.name)["index_config"]["embedding"] == "two"
