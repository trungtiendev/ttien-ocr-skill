# ttien-ocr-skill

Gói dự án & AI Agent Skill OCR **chạy hoàn toàn cục bộ (100% offline sau khi tải model)** dựa trên **Chandra OCR 2** và **llama.cpp GGUF**.

- **Đa nền tảng:** Windows (CUDA / Vulkan / CPU), macOS Apple Silicon (Metal), Linux (CUDA / Vulkan / CPU).
- **Tự động cài đặt trên máy mới:** Clone repo và chạy 1 lệnh — tự tạo `.venv`, cài `chandra-ocr`, tải `llama.cpp` khớp GPU/OS, và tải model GGUF từ HuggingFace (`prithivMLmods/chandra-ocr-2-GGUF`).
- **Tùy chọn nhiều mức lượng tử hóa (Quantization):** Tự gợi ý bản phù hợp với VRAM/RAM của máy (từ `Q2_K` ~1.98 GB đến `F16` ~9.03 GB) hoặc cho phép bạn chọn/chuyển đổi bất cứ lúc nào.
- **Tích hợp xuất file Word (`.docx`) có cấu trúc:** Khi sử dụng qua AI Agent, skill sẽ hỏi xem bạn có muốn tạo thêm file `.docx` trình bày chuyên nghiệp từ kết quả OCR hay không, sử dụng bộ `docx` skill (`docx-js` + trình kiểm chuẩn OOXML XSD) tích hợp sẵn.
- **Tương thích các AI Agent phổ biến:** Tự động gắn skill vào **Claude Code**, **Codex**, **Antigravity**, và **OpenCode**.

---

## 1. Cài đặt nhanh trên máy mới

### Yêu cầu trước
- **Python >= 3.10** (khuyên dùng cài thêm [`uv`](https://docs.astral.sh/uv/) để cài gói nhanh hơn)
- Kết nối mạng trong lần đầu cài để tải `chandra-ocr`, `llama.cpp` và model GGUF từ HuggingFace.

### Windows (PowerShell)
```powershell
git clone https://github.com/trungtiendev/ttien-ocr-skill.git ttien-ocr-skill
cd ttien-ocr-skill

# Chế độ tương tác: tự nhận diện GPU/RAM và hiện menu chọn bản lượng tử hóa
.\install.ps1

# Hoặc cài tự động hoàn toàn không cần hỏi:
.\install.ps1 --non-interactive --quant auto
# Hoặc chỉ định thẳng bản quant:
.\install.ps1 --quant Q4_K_M --non-interactive
```

### macOS / Linux
```bash
git clone https://github.com/trungtiendev/ttien-ocr-skill.git ttien-ocr-skill
cd ttien-ocr-skill
chmod +x install.sh

# Chế độ tương tác (hiện menu chọn bản lượng tử hóa)
./install.sh

# Hoặc tự động theo phần cứng máy:
./install.sh --quant auto --non-interactive
```

### Nếu bạn phân phối qua `npx skills`
Khi đã đẩy repo này lên GitHub, người khác có thể cài skill trước rồi chạy `setup_env.py`:
```bash
npx skills add trungtiendev/ttien-ocr-skill -g
python ~/.agents/skills/ttien-ocr-skill/scripts/setup_env.py
```

---

## 2. Bảng lựa chọn bản lượng tử hóa (Quantization)

Mặc định trình cài đặt tự đọc VRAM/RAM của máy để gợi ý bản tối ưu. Bạn có thể xem toàn bộ danh sách bất cứ lúc nào bằng `models`:

| Quant | Dung lượng model | MMProj khuyên dùng | VRAM tối thiểu (GPU) | RAM tối thiểu (CPU) | Phù hợp với |
|---|---:|---|---:|---:|---|
| `Q2_K` | 1.98 GB | `q8_0` (0.34 GB) | 3.5 GB | 6 GB | Máy yếu / test nhanh |
| `Q3_K_S` | 2.18 GB | `q8_0` (0.34 GB) | 4.0 GB | 6 GB | GPU 4 GB / Laptop 8 GB |
| `Q3_K_M` | 2.36 GB | `q8_0` (0.34 GB) | 4.0 GB | 8 GB | **Tốt nhất cho GPU 4 GB hoặc CPU 8 GB RAM** |
| `Q3_K_L` | 2.51 GB | `q8_0` (0.34 GB) | 4.5 GB | 8 GB | GPU 4.5–5 GB |
| `Q4_0` | 2.70 GB | `f16` (0.63 GB) | 5.5 GB | 8 GB | Chạy CPU nhanh |
| `Q4_K_S` | 2.72 GB | `f16` (0.63 GB) | 5.5 GB | 8 GB | GPU 6 GB (nhẹ hơn Q4_K_M) |
| `Q4_K_M` | 2.86 GB | `f16` (0.63 GB) | 6.0 GB | 8 GB | **Mặc định cân bằng (GPU 6–8 GB / CPU >= 12 GB)** |
| `Q5_K_S` | 3.19 GB | `f16` (0.63 GB) | 7.0 GB | 10 GB | Bảng biểu & chữ nhỏ |
| `Q5_0` | 3.19 GB | `f16` (0.63 GB) | 7.0 GB | 10 GB | GPU 8 GB |
| `Q5_K_M` | 3.27 GB | `f16` (0.63 GB) | 7.5 GB | 12 GB | **Khuyên dùng cho GPU 8 GB** (chữ viết tay, LaTeX) |
| `Q6_K` | 3.71 GB | `f16` (0.63 GB) | 9.0 GB | 12 GB | **Khuyên dùng cho GPU 10–12 GB** |
| `Q8_0` | 4.80 GB | `f16` (0.63 GB) | 12.0 GB | 16 GB | **Gần như không suy hao (GPU >= 16 GB / Mac >= 24 GB)** |
| `BF16` | 9.03 GB | `bf16` (0.63 GB) | 16.0 GB | 24 GB | Nguyên bản BF16 |
| `F16` | 9.03 GB | `f16` (0.63 GB) | 16.0 GB | 24 GB | Nguyên bản FP16 |

---

## 3. Chuyển đổi / Tải thêm bản lượng tử hóa

Sau khi cài đặt, bạn có thể đổi sang bản nặng hơn hoặc nhẹ hơn bất cứ lúc nào — script sẽ tự tải file còn thiếu từ HuggingFace vào thư mục `models/`:

```bash
# Xem phần cứng hiện tại và trạng thái các bản quant
python skills/ttien-ocr-skill/scripts/ocr.py models --all

# Tải và chuyển sang dùng Q5_K_M (tự khởi động lại server nếu đang chạy)
python skills/ttien-ocr-skill/scripts/ocr.py switch Q5_K_M --restart

# Thử dùng Q3_K_M với mmproj q8_0 cho nhẹ VRAM
python skills/ttien-ocr-skill/scripts/ocr.py switch Q3_K_M --mmproj q8_0 --restart

# Chỉ tải trước Q8_0 về máy mà chưa kích hoạt
python skills/ttien-ocr-skill/scripts/ocr.py download Q8_0
```

---

## 4. Sử dụng CLI trực tiếp

`ocr.py` tự động bật `llama-server` ở chế độ nền nếu chưa chạy, thực hiện OCR, rồi giữ server chạy để các lần sau không mất thời gian nạp lại model (hoặc thêm `--stop-after` để tắt ngay giải phóng VRAM).

```bash
# Kiểm tra toàn bộ môi trường
python skills/ttien-ocr-skill/scripts/ocr.py doctor

# OCR ra terminal (Markdown sạch trên stdout)
python skills/ttien-ocr-skill/scripts/ocr.py run tai-lieu.pdf --stdout

# OCR ra thư mục (gồm .md, .html, _chunks.json, _metadata.json và ảnh trích xuất)
python skills/ttien-ocr-skill/scripts/ocr.py run tai-lieu.pdf ./output

# Chỉ OCR trang 1 đến 5 và trang 7 (đánh số trang từ 1)
python skills/ttien-ocr-skill/scripts/ocr.py run tai-lieu.pdf ./output --page-range "1-5,7"

# OCR cả thư mục và tự tắt server khi xong
python skills/ttien-ocr-skill/scripts/ocr.py run ./scans ./output --recursive --stop-after

# Quản lý server thủ công
python skills/ttien-ocr-skill/scripts/ocr.py server status
python skills/ttien-ocr-skill/scripts/ocr.py server stop
```

### Xử lý hàng loạt thư mục lớn (hàng nghìn hồ sơ / PDF scan)

Khi có thư mục chứa nhiều cấp thư mục con và hàng nghìn file (chạy **100% offline trên máy**, an toàn cho hồ sơ cá nhân nhạy cảm), hãy dùng lệnh `batch` thay cho `run --recursive`:

- **Giữ nguyên cây thư mục con** (không bao giờ ghi đè dù các thư mục con có file trùng tên).
- **Tự động Resume (tiếp tục dở dang):** File nào đã OCR xong sẽ tự động bỏ qua; nếu bấm `Ctrl+C` hoặc tắt máy giữa chừng, chạy lại đúng lệnh đó để tiếp tục.
- **Tự hồi phục server:** Tự khởi động lại `llama-server` nếu gặp timeout/treo; mặc định `--max-workers 1 --batch-size 4` ổn định cho máy cá nhân.
- **Theo dõi tiến độ & file lỗi:** Ghi `_batch_manifest.jsonl` và `_batch_failed.txt` kèm ETA.

```bash
# 1. Xem trước số lượng file cần chạy (không OCR)
python skills/ttien-ocr-skill/scripts/ocr.py batch "D:/HoSo" "D:/KetQua" --dry-run

# 2. Chạy thử 10 file đầu tiên, chỉ lấy Markdown cho nhẹ ổ cứng
python skills/ttien-ocr-skill/scripts/ocr.py batch "D:/HoSo" "D:/KetQua" --limit 10 --no-images --no-html --no-chunks

# 3. Chạy toàn bộ (có thể ngắt giữa chừng và chạy lại để resume), xong tự tắt server
python skills/ttien-ocr-skill/scripts/ocr.py batch "D:/HoSo" "D:/KetQua" --no-images --stop-after

# 4. Chạy lại riêng các file lỗi (nếu có)
python skills/ttien-ocr-skill/scripts/ocr.py batch "D:/HoSo" "D:/KetQua" --retry-failed
```

### Cập nhật skill trên máy đã cài

```powershell
# Windows: kéo code mới từ GitHub + làm mới liên kết skill cho cả 4 AI Agent
.\update.ps1

# Cập nhật luôn gói Python (chandra-ocr, huggingface-hub) và bản llama.cpp mới nhất
.\update.ps1 --all
```

```bash
# macOS / Linux
./update.sh
./update.sh --upgrade-deps --upgrade-llama
```

Hoặc gọi trực tiếp từ bất kỳ thư mục nào qua `ocr.py update [--upgrade-deps] [--upgrade-llama] [--all]`.

---

## 5. Dùng trong AI Agents (Claude Code, Codex, Antigravity, OpenCode)

Trình cài đặt tự động liên kết `ttien-ocr-skill` tới:
- **Antigravity**: `~/.agents/skills/ttien-ocr-skill`
- **Claude Code**: `~/.claude/skills/ttien-ocr-skill`
- **Codex**: `~/.codex/skills/ttien-ocr-skill`
- **OpenCode**: `~/.config/opencode/skills/ttien-ocr-skill`

Bạn có thể yêu cầu Agent ở bất kỳ thư mục dự án nào, ví dụ:
- *"Dùng ttien-ocr-skill để OCR file `hoa-don.pdf` trang 1-3 sang Markdown."*
- *"Kiểm tra các bản quant của ttien-ocr-skill và chuyển sang `Q5_K_M`."*

Mỗi khi bạn gọi `ttien-ocr-skill` để OCR tài liệu (nếu bạn chưa nêu rõ trước là chỉ lấy Markdown hoặc xuất Word), Agent sẽ **chủ động hỏi bạn có muốn tạo thêm file Word (`.docx`) trình bày có cấu trúc** từ kết quả OCR hay không. Nếu bạn đồng ý, Agent sẽ tự động dùng bộ [`docx`](skills/ttien-ocr-skill/docx/DOCX_SKILL.md) tích hợp sẵn trong `skills/ttien-ocr-skill/docx/`.

### Xuất & kiểm chuẩn file Word (`.docx`) tích hợp

- **Yêu cầu bổ sung:** Đã cài **Node.js** (để chạy `docx-js`). Thư viện npm `docx` được tự động cài cục bộ vào `tools/docx-js/` khi cài đặt hoặc trong lần đầu chạy `docx-run`. (Tuỳ chọn thêm LibreOffice `soffice` + `pdftoppm` nếu muốn render kiểm tra trực quan).
- **Lệnh CLI hỗ trợ đa nền tảng:**

```bash
# Chạy script Node.js (docx-js) với NODE_PATH tự động trỏ tới gói docx đã cài
python skills/ttien-ocr-skill/scripts/ocr.py docx-run build_docx.js

# Kiểm chuẩn XML/XSD OOXML và xóa directory entries trong ZIP .docx
python skills/ttien-ocr-skill/scripts/ocr.py docx-check ket-qua.docx
```

---

## Giấy phép

- Mã nguồn trong dự án này phát hành theo giấy phép **Apache-2.0** (xem [LICENSE](LICENSE)).
- Bộ `docx` skill tích hợp tại `skills/ttien-ocr-skill/docx/` tuân theo giấy phép **Apache-2.0** (xem [docx LICENSE](skills/ttien-ocr-skill/docx/LICENSE.txt)).
- Trọng số model **Chandra OCR 2** tải từ HuggingFace tuân theo giấy phép **OpenRAIL-M** của Datalab.
