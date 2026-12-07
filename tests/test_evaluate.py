from evaluate import score


def hit(text, line=1):
    return {
        "source_id": "notes.md",
        "text": text,
        "spans": [
            {
                "block": 1,
                "start": 0,
                "end": len(text),
                "location": {"line_start": line, "line_end": line},
            }
        ],
    }


def test_recall_counts_distinct_gold_and_first_relevant_rank():
    gold = [
        {"source_id": "notes.md", "lines": [n, n], "quote": v}
        for n, v in [(1, "alpha"), (2, "beta")]
    ]
    hits = [
        hit("other", 3),
        hit("alpha"),
        hit("alpha"),
        hit("other", 3),
        hit("other", 3),
        hit("beta", 2),
    ]
    assert score(hits, gold, {"notes.md": ["alpha", "beta", "other"]}) == {
        "recall_at_5": 0.5,
        "mrr_at_10": 0.5,
        "evidence_ranks": [2, 6],
    }


def test_quote_in_wrong_line_of_same_block():
    h = hit("same\nelse")
    h["spans"][0]["location"]["line_end"] = 2
    gold = [{"source_id": "notes.md", "lines": [2, 2], "quote": "same"}]
    assert score([h], gold, {"notes.md": ["same", "else"]})["mrr_at_10"] == 0
    assert score([h], [], {})["recall_at_5"] is None
