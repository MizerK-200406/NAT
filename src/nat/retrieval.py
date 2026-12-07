"""Retrieve evidence with one local embedding model at a time."""

from time import perf_counter

from .ollama_client import EMBED_MODEL, check_local_model, embed, release_models


def fuse(vector, lexical, limit=10):
    merged = {}
    for field, hits in (("vector_rank", vector), ("bm25_rank", lexical)):
        for rank, hit in enumerate(hits, 1):
            entry = merged.setdefault(
                hit["chunk_id"],
                {**hit, "vector_rank": None, "bm25_rank": None, "rrf": 0.0},
            )
            entry[field] = rank
            entry["rrf"] += 1 / (60 + rank)
    # Resolve equal RRF scores by vector rank, then stable chunk identity.
    ordered = sorted(
        merged.values(),
        key=lambda h: (-h["rrf"], h["vector_rank"] or float("inf"), h["chunk_id"]),
    )
    return [{**hit, "rank": i} for i, hit in enumerate(ordered[:limit], 1)]


def retrieve(question, store, *, timings=None, hybrid=False, branches=None):
    if not question.strip():
        raise ValueError("Câu hỏi rỗng.")
    check_local_model(EMBED_MODEL)
    release_models()
    try:
        (vector,) = embed([question], timings=timings)
    finally:
        start = perf_counter()
        release_models()
        if timings is not None:
            timings["embed_unload_s"] = perf_counter() - start
    start = perf_counter()
    hits = store.search(vector, limit=10)
    if hybrid:
        lexical = store.lexical_search(question)
        if branches is not None:
            branches.update(vector=hits, bm25=lexical)
        hits = fuse(hits, lexical)
    if timings is not None:
        timings["search_s"] = perf_counter() - start
    return hits
