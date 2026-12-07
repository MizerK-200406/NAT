import argparse
import json
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from .chunking import chunk_document, load_tokenizer
from .readers import read_document


def main():
    parser = argparse.ArgumentParser(description="Hỏi đáp trên tài liệu local.")
    commands = parser.add_subparsers(dest="command", required=True)
    views = commands.add_parser("inspect").add_subparsers(dest="view", required=True)
    for name in ("retrieval", "prompt", "ask"):
        query = commands.add_parser(name) if name == "ask" else views.add_parser(name)
        query.add_argument("question")
        query.add_argument("--db", type=Path, default=Path("data/index"))
        query.add_argument(
            "--tokenizer", type=Path, default=Path("data/models/qwen/tokenizer.json")
        )
    fts = commands.add_parser(
        "build-fts", help="Tạo lại chỉ mục BM25 trên kho đã index."
    )
    fts.add_argument("--ascii-folding", action="store_true")
    fts.add_argument("--db", type=Path, default=Path("data/index"))
    delete = commands.add_parser("delete", help="Xoá chunk theo source_id.")
    delete.add_argument("source_id")
    delete.add_argument("--db", type=Path, default=Path("data/index"))
    files = argparse.ArgumentParser(add_help=False)
    files.add_argument("file", type=Path)
    files.add_argument("--root", type=Path, required=True)
    files.add_argument("--artifacts", type=Path, default=Path("data/models/docling"))
    files.add_argument(
        "--tokenizer", type=Path, default=Path("data/models/qwen/tokenizer.json")
    )
    index = commands.add_parser("index", parents=[files])
    index.add_argument("--db", type=Path, default=Path("data/index"))
    for name in ("text", "chunks"):
        inspect = views.add_parser(name, parents=[files])
        inspect.add_argument("--pages", nargs=2, type=int, metavar=("FIRST", "LAST"))
    args = parser.parse_args()
    try:
        if args.command in ("ask", "index", "build-fts", "delete") or args.view in (
            "retrieval",
            "prompt",
        ):
            from .answering import answer, prepare
            from .indexing import index_file
            from .ollama_client import CHAT_MODEL, check_local_model, release_models
            from .retrieval import retrieve
            from .store import Store

            store = Store(args.db)
            if args.command == "delete":
                print(f"Đã xoá {store.delete_source(args.source_id)} chunk.")
                return 0
            if args.command == "build-fts":
                store.build_fts(args.ascii_folding)
                return 0
            if args.command == "index":
                count = index_file(
                    args.file, args.root, store, args.artifacts, args.tokenizer
                )
                print(f"Đã ghi {count} chunk." if count else "Nguồn đã khớp, bỏ qua.")
                return 0
            hits = retrieve(args.question, store, hybrid=store.has_fts())
            request, sources, estimate = prepare(
                args.question, hits, load_tokenizer(args.tokenizer)
            )
            if args.command == "ask":
                check_local_model(CHAT_MODEL)
                try:
                    result = answer(request, sources)
                finally:
                    release_models()
            elif args.view == "prompt":
                result = {
                    "request": request,
                    "sources": sources,
                    "estimated_prompt_tokens": estimate,
                }
            else:
                selected = {s["chunk_id"] for s in sources}
                result = [{**h, "selected": h["chunk_id"] in selected} for h in hits]
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        doc = read_document(args.file, args.root, args.artifacts, args.pages)
        records = (
            doc.blocks
            if args.view == "text"
            else chunk_document(doc, load_tokenizer(args.tokenizer))
        )
        for row in records:
            record = {
                "source_id": doc.source_id,
                "source_type": doc.source_type,
                "name": doc.name,
                "content_hash": doc.content_hash,
                **asdict(row),
            }
            if args.pages:
                record["preview_pages"] = args.pages
                if "chunk_id" in record:
                    record["chunk_id"] += f"@preview-{args.pages[0]}-{args.pages[1]}"
            print(json.dumps(record, ensure_ascii=False))
    except BrokenPipeError:
        return 0
    except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
