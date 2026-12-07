import pytest

from nat.store import Store


def rows(source, axis):
    vector = [0.0] * 1024
    vector[axis] = 1.0
    return [
        {
            "source_id": source,
            "chunk_id": source + "#1",
            "text": source,
            "spans": [{"page": 1}],
            "vector": vector,
        }
    ]


def test_store_roundtrip(tmp_path):
    store = Store(tmp_path)
    first = rows("O'Brien.md", 0)
    assert store.add_batches([first]) == 1
    store.add_batches([rows("second.md", 1)])
    with pytest.raises(ValueError, match="đã có"):
        store.add_batches([first])
    hits = Store(tmp_path).search(first[0]["vector"])
    assert [hit["source_id"] for hit in hits] == ["O'Brien.md", "second.md"]
    assert hits[0]["spans"] == [{"page": 1}]
    assert hits[0]["_distance"] == pytest.approx(0)


def test_incomplete_source_is_invisible(tmp_path):
    store = Store(tmp_path)

    def interrupted():
        yield rows("failed", 0)
        raise RuntimeError("embed failed")

    with pytest.raises(RuntimeError, match="embed failed"):
        store.add_batches(interrupted())
    assert store.search(rows("failed", 0)[0]["vector"]) == []


def test_native_tokenizer_and_rebuild(tmp_path):
    store = Store(tmp_path)
    for text in ("đọc mã", "đọc mà", "lịch học"):
        store.add_batches([rows(text, 0)])
    store.build_fts(False)
    assert store.has_fts()
    assert [h["text"] for h in store.lexical_search("mã")] == ["đọc mã"]
    assert not store.lexical_search("doc")
    store.build_fts(True)
    for q in ("doc", "ma"):
        assert {h["text"] for h in store.lexical_search(q)} == {"đọc mã", "đọc mà"}
    assert [h["text"] for h in store.lexical_search("lich")] == ["lịch học"]


def test_fusion_uses_branch_ranks_and_unique_ids():
    from nat.retrieval import fuse

    vector = [{"chunk_id": k} for k in ("a", "b", "c")]
    lexical = [{"chunk_id": k} for k in ("b", "d", "a")]
    hits = fuse(vector, lexical)
    assert [h["chunk_id"] for h in hits] == ["b", "a", "d", "c"]
    assert hits[0]["rrf"] == pytest.approx(1 / 62 + 1 / 61)
    assert hits[2]["vector_rank"] is None


def test_replace_and_delete_across_both_branches(tmp_path):
    store = Store(tmp_path)
    source = "O'Brien.md"
    old = rows(source, 0)
    old[0]["text"] = "antique"
    store.add_batches([old])
    store.add_batches([rows("keep", 1)])
    store.build_fts(True)
    new = rows(source, 1)
    new[0].update(text="mới", chunk_id="changed#1")

    def broken():
        yield new
        raise RuntimeError("embed failed")

    with store.writer():
        with pytest.raises(RuntimeError):
            store.write_batches(broken(), replace=True)
        assert store.lexical_search("antique")
        assert not store.lexical_search("moi")
        store.write_batches([new], replace=True)
    assert not store.lexical_search("antique")
    assert [h["text"] for h in store.lexical_search("moi")] == ["mới"]
    assert {h["text"] for h in store.search(old[0]["vector"])} == {"keep", "mới"}
    assert store.delete_source(source) == 1
    assert store.delete_source(source) == 0
    assert not store.lexical_search("moi")
    assert [h["text"] for h in store.search(old[0]["vector"])] == ["keep"]
