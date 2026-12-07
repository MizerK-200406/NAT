import io
import json
import subprocess
import sys
from argparse import Namespace
from pathlib import Path

import profile_memory as probe
import profile_worker as workload
import pytest


def test_passages_are_nonempty_and_bounded():
    passages = workload.sample_passages("Văn bản tiếng Việt. " * 1000)
    assert len(passages) == 4
    assert all(0 < len(p) <= 1200 for p in passages)
    with pytest.raises(ValueError):
        workload.sample_passages("   ")


@pytest.mark.parametrize("vector", [[0.0] * 1023, [float("nan")] * 1024])
def test_reject_invalid_embedding(monkeypatch, vector):
    monkeypatch.setattr(workload, "ollama_api", lambda *_: {"embeddings": [vector]})
    with pytest.raises(ValueError, match="BGE-M3"):
        workload.embed(["đoạn văn"], 1)


def test_batch_one_and_chat_settings(monkeypatch):
    calls = []

    def api(endpoint, body):
        calls.append((endpoint, body))
        if endpoint == "embed":
            return {"embeddings": [[0.1] * 1024]}
        return {
            "done": True,
            "message": {"content": "Bằng chứng [3]"},
            "prompt_eval_count": 99,
        }

    monkeypatch.setattr(workload, "ollama_api", api)
    passages = ["Một", "Hai", "Ba", "Bốn"]
    assert workload.embed(passages, 1) == {"vectors": 4, "dimensions": 1024}
    assert workload.chat(passages)["prompt_tokens"] == 99
    assert [body["input"] for _, body in calls[:-1]] == [[p] for p in passages]
    assert all(body["truncate"] is False for _, body in calls[:-1])
    endpoint, body = calls[-1]
    assert endpoint == "chat"
    assert body["model"] == "qwen3.5:2b-q4_K_M" and body["think"] is False
    assert body["options"]["num_ctx"] == 4096
    assert "[4] Bốn" in body["messages"][1]["content"]


def measurement(available, vram):
    return {
        "ram_used_mib": 11000 - available,
        "available_mib": available,
        "swap_used_mib": 1,
        "vram_used_mib": vram,
    }


def test_ram_floor_kills_worker_and_records_failing_sample(tmp_path, monkeypatch):
    worker = tmp_path / "slow_worker.py"
    worker.write_text("import time\ntime.sleep(60)\n")
    monkeypatch.setattr(probe, "WORKER", worker)
    samples = iter([measurement(1536, 100), measurement(1535, 400)])
    monkeypatch.setattr(probe, "memory_sample", lambda: next(samples))
    output = io.StringIO()
    summary = {}
    monitor = probe.Monitor(output, summary, 1.5)
    with pytest.raises(RuntimeError, match="1535"):
        monitor.run("parse", [])
    assert len(output.getvalue().splitlines()) == 2
    assert summary["parse"]["min_available_mib"] == 1535
    assert summary["parse"]["peak_vram_mib"] == 400
    assert summary["parse"]["peak_ram_mib"] == 9465


def test_ps_rejects_two_models(monkeypatch):
    monkeypatch.setattr(
        probe, "command", lambda *_: "NAME ID\nbge-m3:latest one\nqwen two"
    )
    with pytest.raises(RuntimeError, match="2 model"):
        probe.ps_snapshot({"ollama_ps": []}, "embed")


@pytest.mark.parametrize("fail_embed", [False, True])
def test_sequential_files_and_cleanup(tmp_path, monkeypatch, fail_embed):
    pdfs = [tmp_path / "short.pdf", tmp_path / "largest.pdf"]
    for pdf in pdfs:
        pdf.touch()
    args = Namespace(
        pdf=pdfs,
        artifacts=tmp_path,
        batch_size=4,
        min_available_gib=1.5,
        pages_per_batch=None,
    )
    loaded = [workload.CHAT_MODEL]
    events = []

    def command(*args):
        if args[:2] == ("ollama", "ps"):
            return "NAME ID\n" + "\n".join(loaded)
        if args[:2] == ("ollama", "stop"):
            events.append(("stop", args[2]))
            if fail_embed and args[2] == workload.EMBED_MODEL:
                raise RuntimeError("cleanup failed")
            loaded.remove(args[2])
        return ""

    def api(endpoint, body=None):
        if endpoint == "show":
            return {}
        if endpoint == "version":
            return {"version": "test"}
        return {
            "models": [
                {"name": model, "digest": "abc"}
                for model in (workload.CHAT_MODEL, workload.EMBED_MODEL)
            ]
        }

    class FakeMonitor:
        def sample(self, phase):
            pass

        def run(self, label, args):
            phase, folder = args[:2]
            events.append((phase, label))
            assert not loaded
            if phase == "parse":
                result = {"pages": 1, "passages": ["x"] * 4}
            elif phase == "embed":
                loaded.append(workload.EMBED_MODEL)
                if fail_embed:
                    raise RuntimeError("RAM floor")
                result = {"vectors": 4, "dimensions": 1024}
            else:
                loaded.append(workload.CHAT_MODEL)
                result = {"answer": "x"}
            (Path(folder) / f"{phase}.json").write_text(json.dumps(result))

    monkeypatch.setattr(probe, "version", lambda _: "test")
    monkeypatch.setattr(probe, "command", command)
    monkeypatch.setattr(probe, "ollama_api", api)
    report = {"files": [], "ollama_ps": []}
    if fail_embed:
        with pytest.raises(RuntimeError, match="RAM floor"):
            probe.profile(args, report, FakeMonitor())
        assert report["cleanup_error"] == "cleanup failed"
        assert events[-1] == ("stop", workload.EMBED_MODEL)
    else:
        probe.profile(args, report, FakeMonitor())
        assert [name for name, _ in events] == ["stop"] + [
            "parse",
            "embed",
            "stop",
            "chat",
            "stop",
        ] * 2
        assert len(report["files"]) == 2
        assert not loaded


def test_cli_missing_files_creates_failed_report(tmp_path):
    result = subprocess.run(
        [
            sys.executable,
            probe.__file__,
            "--pdf",
            tmp_path / "one.pdf",
            "--pdf",
            tmp_path / "two.pdf",
            "--output",
            tmp_path,
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    summary = json.loads(next(tmp_path.glob("*/summary.json")).read_text())
    assert summary["min_available_gib"] == 1.5
    assert summary["status"] == "failed"
    assert "Thiếu PDF mẫu" in summary["error"]
    assert summary["phases"] == {}


def test_ranges_cover_every_page_including_short_final_batch(tmp_path, monkeypatch):
    monkeypatch.setattr(probe.subprocess, "check_output", lambda *a, **kw: "Pages: 5\n")
    calls = []

    class Monitor:
        def run(self, label, args):
            first, last = map(int, args[-2:])
            calls.append((first, last))
            prefix = "" if first == 1 else "abcdefgh"
            (tmp_path / "parse.json").write_text(json.dumps({"prefix": prefix}))

    probe.parse_in_ranges(
        Monitor(), "parse", ["parse", tmp_path, "--pdf", "test.pdf"], 2
    )
    assert calls == [(1, 2), (3, 4), (5, 5)]
    result = json.loads((tmp_path / "parse.json").read_text())
    assert result == {"pages": 5, "passages": ["abcd", "efgh", "abcd", "efgh"]}
