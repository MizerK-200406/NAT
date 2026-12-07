def normalized(text):
    return " ".join(text.split())


def covers(hit, evidence, markdown_lines):
    """Match text only inside the annotated coordinates of this source."""
    if hit["source_id"] != evidence["source_id"]:
        return False
    cursor = 0
    previous = None
    pieces = []
    for span in hit["spans"]:
        if previous is not None and previous != span["block"]:
            cursor += 2
        length = span["end"] - span["start"]
        piece = hit["text"][cursor : cursor + length]
        cursor += length
        previous = span["block"]
        loc = span["location"]
        if "lines" in evidence:
            lines = markdown_lines[hit["source_id"]]
            first, last = evidence["lines"]
            if last < loc["line_start"] or first > loc["line_end"]:
                continue
            # Find the gold line interval within the original block, then clip
            # it to the slice of this block actually included in the chunk.
            base = loc["line_start"] - 1
            lo = sum(len(line) + 1 for line in lines[base : first - 1])
            hi = sum(len(line) + 1 for line in lines[base : min(last, loc["line_end"])])
            piece = piece[max(0, lo - span["start"]) : max(0, hi - span["start"])]
        elif not any(
            key in evidence and evidence[key] == loc.get(key)
            for key in ("paragraph", "page")
        ):
            continue
        pieces.append(piece)
    return normalized(evidence["quote"]) in normalized(" ".join(pieces))


def score(hits, evidence, markdown_lines):
    if not evidence:
        return {"recall_at_5": None, "mrr_at_10": None, "evidence_ranks": []}
    ranks = [
        next(
            (i for i, h in enumerate(hits[:10], 1) if covers(h, e, markdown_lines)),
            None,
        )
        for e in evidence
    ]
    first = min((rank for rank in ranks if rank), default=None)
    return {
        "recall_at_5": sum(rank is not None and rank <= 5 for rank in ranks)
        / len(ranks),
        "mrr_at_10": 1 / first if first else 0,
        "evidence_ranks": ranks,
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(
        description="Chấm Recall@5 và MRR@10 cho từng truy vấn."
    )
    parser.add_argument(
        "records", help="JSONL gồm hits, evidence và markdown_lines (nếu có)."
    )
    args = parser.parse_args()
    with open(args.records, encoding="utf-8") as records:
        for line in records:
            record = json.loads(line)
            print(
                json.dumps(
                    score(
                        record["hits"],
                        record["evidence"],
                        record.get("markdown_lines", {}),
                    )
                )
            )
