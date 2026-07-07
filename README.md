# Video Dub Tool — Tự động dịch + lồng tiếng + phụ đề tiếng Việt

Pipeline: **Video gốc** → tách audio → nhận diện giọng nói (Whisper) → dịch
sang tiếng Việt (Gemini) → sinh giọng đọc AI (Vbee) → ghép audio + phụ đề →
**Video hoàn chỉnh (đã lồng tiếng Việt + phụ đề)**.

## 1. Cài đặt

```bash
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Cần cài sẵn **ffmpeg** trên máy (đã có sẵn `ffprobe` đi kèm):
- macOS: `brew install ffmpeg`
- Ubuntu/Debian: `sudo apt install ffmpeg`
- Windows: tải tại https://ffmpeg.org và thêm vào PATH

## 2. Lấy API key / token

**Gemini API key:**
1. Vào https://aistudio.google.com/app/apikey
2. Tạo key mới, copy vào `.env`

**Vbee App-Id & Token:**
1. Vào https://studio.vbee.vn/apps
2. Chọn "Tích hợp API" → "Tạo ứng dụng"
3. Đặt tên, chọn hạn dùng (khuyến nghị Vĩnh viễn hoặc theo nhu cầu)
4. Copy **App-Id** và **Token** hiển thị sau khi tạo, dán vào `.env`

Copy file mẫu rồi điền:
```bash
cp .env.example .env
```

## 3. Chọn giọng đọc

Xem danh sách giọng đọc tiếng Việt khả dụng (kèm link nghe demo):
```bash
python list_voices.py
```
Copy mã giọng (`code`) ưng ý vào `VBEE_VOICE_CODE` trong `.env`, hoặc truyền
trực tiếp bằng cờ `--voice` khi chạy.

## 4. Chạy pipeline

```bash
python main.py input.mp4 output.mp4
```

Các tuỳ chọn:
```bash
python main.py input.mp4 output.mp4 \
    --voice sg_female_thaotrinh_full_48k-fhg \
    --whisper-model medium \
    --no-burn-subs      # xuất phụ đề mềm thay vì in cứng lên hình
```

- `--whisper-model`: `tiny` (nhanh, kém chính xác) → `large-v3` (chậm hơn, chính xác nhất).
  Với máy không có GPU, khuyến nghị `small` hoặc `medium`.
- Mặc định phụ đề được **in cứng** lên hình (burn-in) vì đa số người xem trên
  Facebook/TikTok xem video ở chế độ tắt tiếng — có phụ đề cứng giúp tăng
  tương tác. Dùng `--no-burn-subs` nếu muốn phụ đề mềm (người xem tự bật/tắt).

Kết quả: file video output + file `.srt` phụ đề tiếng Việt được lưu cạnh nhau.

## 5. Cấu trúc project

```
video_dub_tool/
├── config.py            # đọc biến môi trường (.env)
├── transcribe.py         # tách audio + nhận diện giọng nói (Whisper)
├── translate_gemini.py   # dịch sang tiếng Việt bằng Gemini
├── tts_vbee.py            # gọi Vbee TTS API (submit / poll / download)
├── audio_sync.py          # canh khớp thời lượng + ghép track audio
├── subtitle_utils.py      # xuất file .srt
├── build_video.py         # ghép audio + phụ đề vào video gốc (ffmpeg)
├── list_voices.py         # tiện ích liệt kê giọng đọc Vbee
└── main.py                 # chạy toàn bộ pipeline (CLI)
```

## Lưu ý quan trọng

- **Chi phí**: Whisper chạy local (miễn phí, chỉ tốn CPU/GPU máy bạn). Gemini
  và Vbee tính phí theo lượng ký tự/token sử dụng — kiểm tra bảng giá của
  từng bên trước khi chạy video dài/số lượng lớn.
- **Vbee webhookUrl**: API Vbee yêu cầu tham số `webhookUrl` trong request,
  nhưng code này **không** dựng webhook server — thay vào đó chủ động polling
  qua "Get Request" endpoint để lấy kết quả, nên chỉ cần một URL hợp lệ bất kỳ
  ở tham số này là đủ.
- **Audio link của Vbee chỉ tồn tại 3 phút** sau khi có kết quả — code đã tự
  động tải về ngay khi nhận, không cần bạn can thiệp.
- **Canh khớp thời lượng**: mỗi câu được co giãn tốc độ (giữ nguyên cao độ
  giọng) để khớp đúng khung thời gian câu gốc. Với câu chênh lệch quá lớn về
  độ dài (bản dịch dài hơn nhiều so với câu gốc), giọng đọc có thể hơi nhanh/
  chậm bất thường — có thể cần chỉnh tay bản dịch cho súc tích hơn nếu gặp
  trường hợp này.
- **Ngôn ngữ nguồn**: Whisper tự phát hiện ngôn ngữ gốc của video (không nhất
  thiết phải là tiếng Anh), nên tool này dùng được cho video nguồn ở hầu hết
  ngôn ngữ phổ biến.
