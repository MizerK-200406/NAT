"""Measure observed system RAM and GPU memory for the three local workloads."""

import argparse
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from http.client import HTTPException
from importlib.metadata import version
from pathlib import Path

from profile_worker import (
    CHAT_MODEL,
    CHAT_OPTIONS,
    EMBED_MODEL,
    ollama_api,
    sample_passages,
)

WORKER = Path(__file__).with_name("profile_worker.py")


def command(*args):
    result = subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=10,
        check=False,
        env={**os.environ, "OLLAMA_HOST": "127.0.0.1:11434"},
    )
    if result.returncode:
        raise RuntimeError(
            result.stderr.strip() or result.stdout.strip() or f"Lỗi {args[0]}"
        )
    return result.stdout.strip()


def memory_sample():
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        name, values = line.split(":")
        if name in {"MemTotal", "MemAvailable", "SwapTotal", "SwapFree"}:
            memory[name] = int(values.split()[0]) / 1024  # kernel reports KiB
    gpu = command(
        "nvidia-smi",
        "--id=0",
        "--query-gpu=memory.used",
        "--format=csv,noheader,nounits",
    )
    return {
        "ram_used_mib": memory["MemTotal"] - memory["MemAvailable"],
        "available_mib": memory["MemAvailable"],
        "vram_used_mib": int(gpu),
        "swap_used_mib": memory["SwapTotal"] - memory["SwapFree"],
    }


class Monitor:
    def __init__(self, output, summary, min_available_gib):
        self.output = output
        self.summary = summary
        self.floor_mib = min_available_gib * 1024
        self.start = time.monotonic()

    def sample(self, phase):
        sample = memory_sample()
        elapsed = round(time.monotonic() - self.start, 3)
        record = {"phase": phase, "elapsed_s": elapsed, **sample}
        self.output.write(json.dumps(record) + "\n")
        self.output.flush()
        stats = self.summary.setdefault(
            phase,
            {
                "samples": 0,
                "peak_ram_mib": sample["ram_used_mib"],
                "min_available_mib": sample["available_mib"],
                "peak_vram_mib": sample["vram_used_mib"],
                "initial_swap_mib": sample["swap_used_mib"],
            },
        )
        stats["samples"] += 1
        stats["peak_ram_mib"] = max(stats["peak_ram_mib"], sample["ram_used_mib"])
        stats["min_available_mib"] = min(
            stats["min_available_mib"], sample["available_mib"]
        )
        stats["peak_vram_mib"] = max(stats["peak_vram_mib"], sample["vram_used_mib"])
        stats["swap_delta_mib"] = sample["swap_used_mib"] - stats["initial_swap_mib"]
        if sample["available_mib"] < self.floor_mib:
            raise RuntimeError(
                f"{phase}: MemAvailable còn {sample['available_mib']:.0f} MiB, "
                f"dưới ngưỡng {self.floor_mib:.0f} MiB."
            )

    def run(self, phase, args):
        self.sample(phase)
        with subprocess.Popen([sys.executable, WORKER, *args]) as worker:
            try:
                while True:
                    started = time.monotonic()
                    self.sample(phase)
                    try:
                        status = worker.wait(
                            timeout=max(0, 1 - (time.monotonic() - started))
                        )
                        break
                    except subprocess.TimeoutExpired:
                        continue
                self.sample(phase)
                if status:
                    raise RuntimeError(f"{phase}: tiến trình kết thúc với mã {status}.")
            finally:
                if worker.poll() is None:
                    worker.kill()
                    worker.wait()


def parse_in_ranges(monitor, label, worker_args, size):
    _, folder, _, pdf, *_ = worker_args
    info = subprocess.check_output(
        ["pdfinfo", pdf], text=True, env={**os.environ, "LC_ALL": "C"}
    )
    pages = int(
        next(line.split()[1] for line in info.splitlines() if line.startswith("Pages:"))
    )
    path = Path(folder) / "parse.json"
    prefix = ""
    for first in range(1, pages + 1, size):
        last = min(first + size - 1, pages)
        print(f"{label}: {first}–{last}/{pages}", flush=True)
        monitor.run(label, [*worker_args, "--page-range", str(first), str(last)])
        prefix = (prefix + json.loads(path.read_text())["prefix"])[:4800]
    path.write_text(json.dumps({"pages": pages, "passages": sample_passages(prefix)}))


def ps_snapshot(report, phase):
    listing = command("ollama", "ps")
    report["ollama_ps"].append({"phase": phase, "output": listing})
    lines = listing.splitlines()
    if not lines or not lines[0].split() or lines[0].split()[0] != "NAME":
        raise RuntimeError("Không đọc được danh sách model từ ollama ps.")
    names = [
        line.split()[0].removesuffix(":latest") for line in lines[1:] if line.strip()
    ]
    if len(names) > 1:
        raise RuntimeError(f"{phase}: đang nạp {len(names)} model Ollama.")
    return names


def unload(report, phase, model):
    command("ollama", "stop", model)
    deadline = time.monotonic() + 15
    while ps_snapshot(report, phase):
        if time.monotonic() >= deadline:
            raise RuntimeError(f"{phase}: Ollama chưa giải phóng model.")
        time.sleep(0.25)


def check_inputs(args):
    if len(args.pdf) != 2 or len({p.resolve() for p in args.pdf}) != 2:
        raise ValueError("Cần hai PDF khác nhau: một file ngắn và file nặng nhất.")
    for pdf in args.pdf:
        if pdf.suffix.lower() != ".pdf" or not pdf.is_file():
            raise ValueError(f"Thiếu PDF mẫu: {pdf}")
    if not args.artifacts.is_dir():
        raise ValueError(f"Thiếu thư mục layout Docling: {args.artifacts}")
    if not math.isfinite(args.min_available_gib) or args.min_available_gib < 1.5:
        raise ValueError("Ngưỡng MemAvailable tối thiểu đã duyệt là 1,5 GiB.")


def profile(args, report, monitor):
    check_inputs(args)
    report["docling_version"] = version("docling")
    report["gpu"] = command(
        "nvidia-smi", "--id=0", "--query-gpu=name,memory.total", "--format=csv,noheader"
    )
    report["free_before"] = command("free", "-h")
    report["ollama_version"] = ollama_api("version")["version"]
    tags = {
        m["name"].removesuffix(":latest"): m["digest"]
        for m in ollama_api("tags")["models"]
    }
    for model in (CHAT_MODEL, EMBED_MODEL):
        if not tags.get(model):
            raise ValueError(f"Thiếu model local: {model}")
        info = ollama_api("show", {"model": model})
        if info.get("remote_model") or info.get("remote_host"):
            raise ValueError(f"{model} trỏ tới một model từ xa.")
    report["model_digests"] = {
        model: tags[model] for model in (CHAT_MODEL, EMBED_MODEL)
    }
    loaded = ps_snapshot(report, "before-indexing")
    if loaded:
        if loaded[0] not in {CHAT_MODEL, EMBED_MODEL}:
            raise RuntimeError(f"Model đang được dùng ngoài tác vụ đo: {loaded[0]}")
        unload(report, "before-indexing", loaded[0])
    monitor.sample("idle")

    for index, pdf in enumerate(args.pdf, 1):
        file_report = {"file": str(pdf), "bytes": pdf.stat().st_size}
        report["files"].append(file_report)
        with tempfile.TemporaryDirectory(prefix="nat-profile-") as folder:
            for phase in ("parse", "embed", "chat"):
                label = f"pdf{index}/{phase}"
                print(f"Đang đo {label} ({pdf.name})", flush=True)
                if ps_snapshot(report, label + "/before"):
                    raise RuntimeError(f"{label}: Ollama còn model đang nạp.")
                model = {"embed": EMBED_MODEL, "chat": CHAT_MODEL}.get(phase)
                try:
                    worker_args = [
                        phase,
                        folder,
                        "--pdf",
                        pdf,
                        "--artifacts",
                        args.artifacts,
                        "--batch-size",
                        str(args.batch_size),
                    ]
                    if phase == "parse" and args.pages_per_batch:
                        parse_in_ranges(
                            monitor, label, worker_args, args.pages_per_batch
                        )
                    else:
                        monitor.run(label, worker_args)
                    loaded = ps_snapshot(report, label + "/after")
                    if loaded != ([model] if model else []):
                        raise RuntimeError(
                            f"{label}: model đang nạp khác dự kiến: {loaded}"
                        )
                    result = json.loads((Path(folder) / f"{phase}.json").read_text())
                    if phase == "parse":
                        file_report["pages"] = result["pages"]
                        file_report["passage_lengths"] = [
                            len(value) for value in result["passages"]
                        ]
                    else:
                        file_report[phase] = result
                except BaseException:
                    # A cleanup failure must not hide the low-memory or workload error.
                    if model:
                        try:
                            unload(report, label + "/unload", model)
                        except (
                            RuntimeError,
                            OSError,
                            subprocess.SubprocessError,
                        ) as exc:
                            report["cleanup_error"] = str(exc)
                    raise
                else:
                    if model:
                        unload(report, label + "/unload", model)
                monitor.sample(label + "/released")
    report["free_after"] = command("free", "-h")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, action="append", required=True)
    parser.add_argument("--artifacts", type=Path, default=Path("data/models/docling"))
    parser.add_argument("--output", type=Path, default=Path("data/runs/profile"))
    parser.add_argument("--min-available-gib", type=float, default=1.5)
    parser.add_argument("--batch-size", type=int, choices=[1, 4], default=4)
    parser.add_argument(
        "--pages-per-batch", type=int, help="Số trang PDF mỗi tiến trình Docling."
    )
    args = parser.parse_args()
    if args.pages_per_batch is not None and args.pages_per_batch < 1:
        parser.error("--pages-per-batch phải lớn hơn 0.")
    args.output.mkdir(parents=True, exist_ok=True)
    folder = Path(
        tempfile.mkdtemp(
            prefix=datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ-"),
            dir=args.output,
        )
    )
    report = {
        "status": "failed",
        "python": platform.python_version(),
        "chat_options": CHAT_OPTIONS,
        "think": False,
        "pages_per_batch": args.pages_per_batch,
        "batch_size": args.batch_size,
        "min_available_gib": args.min_available_gib,
        "files": [],
        "phases": {},
        "ollama_ps": [],
    }
    try:
        with (folder / "samples.jsonl").open("w") as output:
            profile(
                args, report, Monitor(output, report["phases"], args.min_available_gib)
            )
        report["status"] = "passed"
    except (
        OSError,
        HTTPException,
        ValueError,
        RuntimeError,
        KeyError,
        ImportError,
        subprocess.SubprocessError,
    ) as exc:
        report["error"] = str(exc)
        print(exc, file=sys.stderr)
    except KeyboardInterrupt:
        report["error"] = "Đã ngắt phép đo."
    finally:
        path = folder / "summary.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        phases = report["phases"]
        if phases:
            for field, label in (("peak_ram_mib", "RAM"), ("peak_vram_mib", "VRAM")):
                phase = max(phases, key=lambda name: phases[name][field])
                print(
                    f"{label} đỉnh quan sát được {phases[phase][field]:.0f} MiB ({phase})"
                )
        print(f"{report['status']}: {path}")
    return int(report["status"] != "passed")


if __name__ == "__main__":
    sys.exit(main())
