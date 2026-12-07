"""HTTP client for the local Ollama service."""

import json
import math
import time
from http.client import HTTPConnection

CHAT_MODEL = "qwen3.5:2b-q4_K_M"
EMBED_MODEL = "bge-m3"
CHAT_OPTIONS = {"num_ctx": 4096, "num_predict": 384, "temperature": 0}


def ollama_api(endpoint, body=None):
    # A direct connection ignores HTTP proxies and never follows redirects.
    connection = HTTPConnection("127.0.0.1", 11434, timeout=300)
    try:
        payload = None if body is None else json.dumps(body).encode()
        connection.request(
            "GET" if body is None else "POST",
            "/api/" + endpoint,
            body=payload,
            headers={"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status != 200:
            raise RuntimeError(f"Ollama /api/{endpoint}: HTTP {response.status}")
        return json.load(response)
    finally:
        connection.close()


def check_local_model(name):
    details = ollama_api("show", {"model": name})
    if details.get("remote_model") or details.get("remote_host"):
        raise ValueError(f"{name} trỏ tới một model từ xa.")


def release_models():
    def loaded():
        return {m["name"].removesuffix(":latest") for m in ollama_api("ps")["models"]}

    names = loaded()
    if names - {CHAT_MODEL, EMBED_MODEL}:
        raise RuntimeError("Ollama đang chạy model ngoài dự án.")
    for name in names:
        ollama_api("generate", {"model": name, "keep_alive": 0, "stream": False})
    deadline = time.monotonic() + 30
    while names and loaded():
        if time.monotonic() >= deadline:
            raise RuntimeError("Ollama chưa giải phóng model.")
        time.sleep(0.25)


def embed(texts, *, timings=None):
    start = time.perf_counter()
    response = ollama_api(
        "embed",
        {"model": EMBED_MODEL, "input": texts, "truncate": False, "keep_alive": "2m"},
    )
    if timings is not None:
        load = response["load_duration"] / 1e9
        timings["embed_load_s"] = load
        timings["embed_s"] = time.perf_counter() - start - load
    vectors = response["embeddings"]
    if len(vectors) != len(texts) or any(
        len(v) != 1024 or not all(math.isfinite(x) for x in v) for v in vectors
    ):
        raise ValueError("BGE-M3 trả về vector không hợp lệ.")
    return vectors
