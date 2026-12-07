# NAT

NAT là CLI hỏi đáp tiếng Việt trên tài liệu PDF có lớp chữ, DOCX và Markdown. Mỗi câu trả lời có trích dẫn để đối chiếu với nguồn. Tài liệu và chỉ mục được xử lý trên máy.

## Chuẩn bị

Dùng Python 3.12, uv và Ollama. Khởi động Ollama trên loopback với OLLAMA_MAX_LOADED_MODELS=1. Tải các model một lần trước khi dùng offline.

```bash
uv sync
ollama pull bge-m3
ollama pull qwen3.5:2b-q4_K_M
uv run docling-tools models download layout -o data/models/docling
mkdir -p data/models/qwen
curl -fL https://huggingface.co/Qwen/Qwen3.5-2B/resolve/main/tokenizer.json -o data/models/qwen/tokenizer.json
```

## Sử dụng

Chạy từ thư mục dự án. Ví dụ sau tạo chỉ mục từ tài liệu mẫu, bật tìm kiếm kết hợp và đặt câu hỏi.

```bash
uv run --offline python -m src.nat.cli index tests/fixtures/handbook.md --root tests/fixtures
uv run --offline python -m src.nat.cli build-fts --ascii-folding
uv run --offline python -m src.nat.cli ask "Buổi đánh giá diễn ra vào ngày nào?"
```

Sau khi sửa tài liệu, chạy lại lệnh index với cùng thư mục nguồn. Dùng `delete handbook.md` trong CLI để xoá tài liệu khỏi chỉ mục.

## Công cụ

- `scripts/evaluate.py` tính Recall@5 và MRR@10 từ các đoạn truy hồi và bằng chứng đã gán nhãn.
- `scripts/profile_memory.py --help` liệt kê tuỳ chọn đo bộ nhớ khi đọc PDF, tạo embedding và sinh văn bản trên Linux với GPU NVIDIA.
