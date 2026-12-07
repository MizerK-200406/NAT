"""Stage one source on disk before loading the embedding model."""

import hashlib
import json
import subprocess
import sys
import tempfile
from itertools import batched
from pathlib import Path

from .documents import source_id
from .ollama_client import (
    EMBED_MODEL,
    check_local_model,
    embed,
    ollama_api,
    release_models,
)


def index_file(path, root, store, artifacts, tokenizer):
    identity = source_id(path, root)
    with store.writer():
        release_models()
        check_local_model(EMBED_MODEL)
        models = ollama_api("tags")["models"]
        digest = next(
            (
                m["digest"]
                for m in models
                if m["name"].removesuffix(":latest") == EMBED_MODEL
            ),
            None,
        )
        if not digest:
            raise ValueError("Thiếu digest của bge-m3 local.")
        config = {
            "pipeline": "docling-2.156.0-layout-cpu-32-noocr-400-overlap0-v1",
            "embedding": digest,
            "tokenizer": file_hash(tokenizer),
        }
        if path.suffix.lower() == ".pdf":
            config["layout_files"] = {
                model_file.relative_to(artifacts).as_posix(): file_hash(model_file)
                for model_file in sorted(artifacts.rglob("*"))
                if model_file.is_file()
                and model_file.suffix in {".json", ".safetensors", ".onnx", ".yaml"}
                and ".cache" not in model_file.parts
            }
        content_hash = file_hash(path)
        previous = store.metadata(identity)
        if (
            previous.get("content_hash") == content_hash
            and previous.get("index_config") == config
        ):
            return 0
        return stage_file(path, root, store, artifacts, tokenizer, config, content_hash)


def file_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def stage_file(path, root, store, artifacts, tokenizer, config, content_hash):
    # A separate process releases the tokenizer and all parser memory before BGE.
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as spool:
        subprocess.run(
            [
                sys.executable,
                "-m",
                "src.nat.cli",
                "inspect",
                "chunks",
                str(path.resolve()),
                "--root",
                str(root.resolve()),
                "--artifacts",
                str(artifacts.resolve()),
                "--tokenizer",
                str(tokenizer.resolve()),
            ],
            cwd=Path(__file__).resolve().parents[2],
            stdout=spool,
            check=True,
        )
        if file_hash(path) != content_hash:
            raise ValueError("Tệp thay đổi trong lúc đọc.")
        spool.seek(0)

        def batches():
            for lines in batched(spool, 4):
                rows = [json.loads(line) for line in lines]
                vectors = embed([row["text"] for row in rows])
                for row, vector in zip(rows, vectors, strict=True):
                    if row["content_hash"] != content_hash:
                        raise ValueError("Hash của chunk khác nguồn.")
                    row["index_config"] = config
                    row["vector"] = vector
                yield rows

            release_models()

        try:
            return store.write_batches(batches(), replace=True)
        except Exception:
            release_models()
            raise
