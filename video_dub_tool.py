

import argparse
import json
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, asdict
from pathlib import Path

import requests
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()


# =============================================================================
# CONFIG
# =============================================================================

class Config:
    # Gemini
    GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
    GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

    # Vbee
    VBEE_APP_ID = os.getenv("VBEE_APP_ID", "")
    VBEE_TOKEN = os.getenv("VBEE_TOKEN", "")
    VBEE_VOICE_CODE = os.getenv("VBEE_VOICE_CODE", "hn_female_ngochuyen_full_48k-fhg")

    VBEE_TTS_URL = "https://api.vbee.vn/v1/tts"
    VBEE_TTS_GET_URL = "https://api.vbee.vn/v1/tts/requests/{request_id}"
    VBEE_VOICES_URL = "https://vbee.vn/api/public/v1/voices"

    # Whisper (nhận diện giọng nói gốc)
    WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "medium")
    WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")
    WHISPER_COMPUTE_TYPE = os.getenv("WHISPER_COMPUTE_TYPE", "int8")

    # Dịch
    TARGET_LANGUAGE_NAME = os.getenv("TARGET_LANGUAGE_NAME", "Tiếng Việt")

    def validate(self):
        missing = []
        if not self.GEMINI_API_KEY:
            missing.append("GEMINI_API_KEY")
        if not self.VBEE_APP_ID:
            missing.append("VBEE_APP_ID")
        if not self.VBEE_TOKEN:
            missing.append("VBEE_TOKEN")
        if missing:
            raise EnvironmentError(
                f"Thiếu biến môi trường: {', '.join(missing)}. "
                f"Hãy tạo file .env cùng thư mục và điền đầy đủ (xem hướng dẫn ở đầu file)."
            )


config = Config()


# =============================================================================
# BƯỚC 1 & 2: TÁCH AUDIO + NHẬN DIỆN GIỌNG NÓI (WHISPER)
# =============================================================================

@dataclass
class Segment:
    id: int
    start: float  # giây
    end: float    # giây
    text: str     # văn bản gốc (ngôn ngữ nguồn)
    translated_text: str = ""


def extract_audio(video_path: str, out_wav_path: str) -> str:
    """Tách audio từ video ra file wav mono 16kHz (chuẩn đầu vào cho whisper)."""
    Path(out_wav_path).parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg", "-y", "-i", video_path,
        "-vn", "-ac", "1", "-ar", "16000",
        "-acodec", "pcm_s16le",
        out_wav_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Lỗi tách audio bằng ffmpeg:\n{result.stderr}")
    return out_wav_path


def get_media_duration(path: str) -> float:
    """Lấy tổng thời lượng (giây) của file audio/video bằng ffprobe."""
    cmd = [
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Lỗi đọc thời lượng bằng ffprobe:\n{result.stderr}")
    return float(result.stdout.strip())


def transcribe_audio(audio_path: str, model_size: str = None):
    """
    Nhận diện giọng nói + timestamp bằng faster-whisper.
    Trả về (danh sách Segment, mã ngôn ngữ nguồn được phát hiện, ví dụ 'en').
    """
    from faster_whisper import WhisperModel

    model_size = model_size or config.WHISPER_MODEL_SIZE
    model = WhisperModel(
        model_size,
        device=config.WHISPER_DEVICE,
        compute_type=config.WHISPER_COMPUTE_TYPE,
    )

    raw_segments, info = model.transcribe(audio_path, vad_filter=True)

    segments = []
    for i, seg in enumerate(raw_segments):
        text = seg.text.strip()
        if not text:
            continue
        segments.append(Segment(id=i, start=seg.start, end=seg.end, text=text))

    return segments, info.language


# =============================================================================
# BƯỚC 3: DỊCH SANG TIẾNG VIỆT (GEMINI)
# =============================================================================

BATCH_SIZE = 25  # số câu mỗi lần gọi Gemini

DEFAULT_STYLE_HINT = (
    "Văn phong tự nhiên, gần gũi, ấm áp, phù hợp video mạng xã hội về "
    "chủ đề triết lý sống, kỹ năng mềm. Giữ đúng ý nghĩa gốc, không dịch "
    "máy móc từng chữ, ưu tiên câu văn mượt mà khi đọc thành tiếng."
)


def _build_translate_prompt(batch, style_hint: str) -> str:
    items = [{"id": s.id, "text": s.text} for s in batch]
    return f"""Bạn là biên dịch viên chuyên nghiệp cho nội dung video mạng xã hội.
Hãy dịch từng câu trong danh sách JSON dưới đây sang {config.TARGET_LANGUAGE_NAME}.

Yêu cầu văn phong: {style_hint}

Quy tắc bắt buộc:
- Giữ nguyên số lượng phần tử và "id" tương ứng.
- Không thêm chú thích, không thêm câu ngoài danh sách.
- Trả về DUY NHẤT một JSON array, mỗi phần tử dạng {{"id": <số>, "translated": "<câu đã dịch>"}}.

Danh sách cần dịch:
{json.dumps(items, ensure_ascii=False)}
"""


def _call_gemini(prompt: str, client) -> list:
    from google.genai import types

    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )
    text = response.text.strip()
    text = text.replace("```json", "").replace("```", "").strip()
    return json.loads(text)


def translate_segments(segments, style_hint: str = DEFAULT_STYLE_HINT, batch_size: int = BATCH_SIZE):
    """Dịch toàn bộ segments sang tiếng Việt, trả về segments đã có translated_text."""
    from google import genai

    if not config.GEMINI_API_KEY:
        raise EnvironmentError("Thiếu GEMINI_API_KEY trong .env")

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    by_id = {s.id: s for s in segments}

    for start in range(0, len(segments), batch_size):
        batch = segments[start:start + batch_size]
        prompt = _build_translate_prompt(batch, style_hint)

        try:
            translated_items = _call_gemini(prompt, client)
        except Exception as e:
            raise RuntimeError(f"Lỗi dịch batch bắt đầu tại segment {batch[0].id}: {e}")

        for item in translated_items:
            seg_id = item.get("id")
            if seg_id in by_id:
                by_id[seg_id].translated_text = item.get("translated", "").strip()

    missing = [s.id for s in segments if not s.translated_text]
    if missing:
        raise RuntimeError(f"Các segment sau chưa được dịch: {missing}. Hãy thử lại hoặc giảm batch_size.")

    return segments


# =============================================================================
# BƯỚC 4: SINH GIỌNG ĐỌC AI (VBEE TTS)
# =============================================================================
# Ghi chú: Vbee bắt buộc tham số "webhookUrl" trong body, nhưng ở đây KHÔNG
# dựng webhook server mà chủ động polling qua "Get Request" endpoint để lấy
# kết quả, nên chỉ cần truyền một URL hợp lệ bất kỳ (dummy) là API vẫn nhận.
# audioLink chỉ tồn tại 3 phút sau khi COMPLETED -> phải tải về ngay.

DUMMY_WEBHOOK = "https://example.com/webhook"


class VbeeError(Exception):
    pass


def _vbee_headers() -> dict:
    return {
        "Authorization": f"Bearer {config.VBEE_TOKEN}",
        "App-Id": config.VBEE_APP_ID,
        "Content-Type": "application/json",
    }


def list_voices(language_code: str = "vi-VN", limit: int = 50) -> list:
    """Lấy danh sách giọng đọc khả dụng (để chọn voiceCode phù hợp)."""
    resp = requests.get(
        config.VBEE_VOICES_URL,
        headers={"Authorization": f"Bearer {config.VBEE_TOKEN}", "App-Id": config.VBEE_APP_ID},
        params={"voiceOwnership": "VBEE", "languageCode": language_code, "limit": limit},
        timeout=30,
    )
    resp.raise_for_status()
    data = resp.json()
    return data.get("result", {}).get("voices", [])


def submit_tts_request(text: str, voice_code: str = None, speed: float = 1.0, output_format: str = "wav") -> str:
    """Gửi 1 yêu cầu tạo giọng đọc, trả về requestId để polling."""
    voice_code = voice_code or config.VBEE_VOICE_CODE
    speed = max(0.25, min(1.9, speed))

    body = {
        "text": text,
        "voiceCode": voice_code,
        "mode": "async",
        "outputFormat": output_format,
        "bitrate": 128,
        "speed": speed,
        "webhookUrl": DUMMY_WEBHOOK,
    }
    resp = requests.post(config.VBEE_TTS_URL, headers=_vbee_headers(), json=body, timeout=30)
    if resp.status_code not in (200, 201):
        raise VbeeError(f"Vbee trả lỗi khi submit request: {resp.status_code} - {resp.text}")

    data = resp.json()
    request_id = data.get("requestId")
    if not request_id:
        raise VbeeError(f"Không nhận được requestId từ Vbee: {data}")
    return request_id


def poll_tts_result(request_id: str, timeout_s: int = 60, interval_s: float = 1.5) -> str:
    """Polling cho tới khi có audioLink (COMPLETED), trả về audioLink."""
    url = config.VBEE_TTS_GET_URL.format(request_id=request_id)
    elapsed = 0.0
    while elapsed < timeout_s:
        resp = requests.get(url, headers=_vbee_headers(), timeout=30)
        if resp.status_code != 200:
            raise VbeeError(f"Vbee trả lỗi khi get request {request_id}: {resp.status_code} - {resp.text}")

        data = resp.json()
        status = data.get("status")
        if status == "COMPLETED":
            return data["audioLink"]
        if status not in ("PROCESSING", None):
            raise VbeeError(f"Request {request_id} thất bại với status={status}: {data}")

        time.sleep(interval_s)
        elapsed += interval_s

    raise VbeeError(f"Request {request_id} timeout sau {timeout_s}s")


def download_audio(audio_link: str, out_path: str) -> str:
    """Tải audio ngay lập tức (link chỉ có hiệu lực 3 phút)."""
    resp = requests.get(audio_link, timeout=30)
    resp.raise_for_status()
    with open(out_path, "wb") as f:
        f.write(resp.content)
    return out_path


def synthesize_to_file(text: str, out_path: str, voice_code: str = None, speed: float = 1.0, output_format: str = "wav") -> str:
    """submit + poll + download trong 1 lần gọi cho 1 đoạn text."""
    request_id = submit_tts_request(text, voice_code=voice_code, speed=speed, output_format=output_format)
    audio_link = poll_tts_result(request_id)
    return download_audio(audio_link, out_path)


# =============================================================================
# BƯỚC 5: CANH KHỚP THỜI LƯỢNG + GHÉP TRACK AUDIO
# =============================================================================

def get_audio_duration_s(path: str) -> float:
    from pydub import AudioSegment
    return len(AudioSegment.from_file(path)) / 1000.0


def _atempo_filter_chain(factor: float) -> str:
    """ffmpeg 'atempo' chỉ nhận factor 0.5-2.0 mỗi lần -> chain nếu ngoài khoảng."""
    filters = []
    remaining = factor
    while remaining > 2.0:
        filters.append("atempo=2.0")
        remaining /= 2.0
    while remaining < 0.5:
        filters.append("atempo=0.5")
        remaining /= 0.5
    filters.append(f"atempo={remaining:.4f}")
    return ",".join(filters)


def stretch_audio_to_duration(in_path: str, out_path: str, target_duration_s: float) -> str:
    """Co giãn tốc độ audio (giữ nguyên cao độ giọng) để khớp đúng target_duration_s."""
    current_duration = get_audio_duration_s(in_path)
    if current_duration <= 0:
        raise ValueError(f"File audio rỗng hoặc lỗi: {in_path}")

    factor = current_duration / target_duration_s
    factor = max(0.4, min(3.0, factor))

    tempo_chain = _atempo_filter_chain(factor)
    cmd = ["ffmpeg", "-y", "-i", in_path, "-filter:a", tempo_chain, out_path]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Lỗi chỉnh tốc độ audio bằng ffmpeg:\n{result.stderr}")
    return out_path


def build_dubbed_track(segment_audio_paths: dict, segments_timing: dict, total_duration_s: float, output_path: str) -> str:
    """Đặt từng đoạn audio vào đúng vị trí thời gian trên track nền im lặng."""
    from pydub import AudioSegment

    canvas = AudioSegment.silent(duration=int(total_duration_s * 1000) + 500)

    for seg_id, audio_path in segment_audio_paths.items():
        start_s, _ = segments_timing[seg_id]
        clip = AudioSegment.from_file(audio_path)
        canvas = canvas.overlay(clip, position=int(start_s * 1000))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fmt = Path(output_path).suffix.lstrip(".") or "wav"
    canvas.export(output_path, format=fmt)
    return output_path


# =============================================================================
# XUẤT PHỤ ĐỀ .SRT
# =============================================================================

def _format_timestamp(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments, out_path: str, use_translated: bool = True) -> str:
    lines = []
    for i, seg in enumerate(segments, start=1):
        text = seg.translated_text if use_translated else seg.text
        lines.append(str(i))
        lines.append(f"{_format_timestamp(seg.start)} --> {_format_timestamp(seg.end)}")
        lines.append(text)
        lines.append("")

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out_path


# =============================================================================
# BƯỚC 6: GHÉP VIDEO CUỐI CÙNG
# =============================================================================

def mux_video(original_video: str, dubbed_audio: str, srt_path: str, output_path: str, burn_subtitles: bool = True) -> str:
    """
    burn_subtitles=True  -> phụ đề cứng (in đè lên hình), phù hợp Facebook/TikTok
                            vì đa số người xem tắt tiếng/không bật CC.
    burn_subtitles=False -> phụ đề mềm, người xem tự bật/tắt.
    """
    if burn_subtitles:
        escaped_srt = srt_path.replace("\\", "/").replace(":", r"\:")
        cmd = [
            "ffmpeg", "-y",
            "-i", original_video,
            "-i", dubbed_audio,
            "-filter_complex", f"[0:v]subtitles='{escaped_srt}'[v]",
            "-map", "[v]", "-map", "1:a",
            "-c:v", "libx264", "-c:a", "aac",
            "-shortest", output_path,
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", original_video,
            "-i", dubbed_audio,
            "-i", srt_path,
            "-map", "0:v", "-map", "1:a", "-map", "2:s",
            "-c:v", "copy", "-c:a", "aac", "-c:s", "mov_text",
            "-shortest", output_path,
        ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Lỗi ghép video cuối cùng bằng ffmpeg:\n{result.stderr}")
    return output_path


# =============================================================================
# PIPELINE CHÍNH
# =============================================================================

def run_pipeline(
    input_video: str,
    output_video: str,
    voice_code: str = None,
    whisper_model_size: str = None,
    burn_subtitles: bool = True,
    keep_temp: bool = False,
):
    config.validate()

    work_dir = Path(tempfile.mkdtemp(prefix="video_dub_"))
    print(f"[*] Thư mục tạm: {work_dir}")

    try:
        print("[1/6] Đang tách audio từ video...")
        raw_audio_path = extract_audio(input_video, str(work_dir / "original_audio.wav"))
        total_duration = get_media_duration(input_video)

        print("[2/6] Đang nhận diện giọng nói gốc (whisper)...")
        segments, detected_lang = transcribe_audio(raw_audio_path, model_size=whisper_model_size)
        print(f"    -> Phát hiện {len(segments)} câu thoại, ngôn ngữ nguồn: {detected_lang}")

        if not segments:
            raise RuntimeError("Không nhận diện được lời thoại nào trong video.")

        print("[3/6] Đang dịch sang tiếng Việt bằng Gemini...")
        segments = translate_segments(segments)

        print("[4/6] Đang tạo giọng đọc AI (Vbee) và canh khớp thời lượng...")
        tts_dir = work_dir / "tts_segments"
        tts_dir.mkdir(exist_ok=True)

        segment_audio_paths = {}
        segments_timing = {}

        for seg in tqdm(segments, desc="    TTS từng câu"):
            target_duration = max(seg.end - seg.start, 0.3)

            raw_tts_path = tts_dir / f"seg_{seg.id}_raw.wav"
            synthesize_to_file(seg.translated_text, str(raw_tts_path), voice_code=voice_code)

            fitted_path = tts_dir / f"seg_{seg.id}_fitted.wav"
            stretch_audio_to_duration(str(raw_tts_path), str(fitted_path), target_duration)

            segment_audio_paths[seg.id] = str(fitted_path)
            segments_timing[seg.id] = (seg.start, seg.end)

        print("[5/6] Đang ghép audio lồng tiếng và xuất phụ đề...")
        dubbed_audio_path = build_dubbed_track(
            segment_audio_paths, segments_timing, total_duration,
            str(work_dir / "dubbed_audio.wav"),
        )
        srt_path = write_srt(segments, str(work_dir / "subtitle_vi.srt"))

        print("[6/6] Đang ghép video hoàn chỉnh...")
        mux_video(input_video, dubbed_audio_path, srt_path, output_video, burn_subtitles=burn_subtitles)

        final_srt_path = str(Path(output_video).with_suffix(".srt"))
        shutil.copy(srt_path, final_srt_path)

        print(f"\n✅ Hoàn tất! Video: {output_video}")
        print(f"✅ Phụ đề: {final_srt_path}")

    finally:
        if not keep_temp:
            shutil.rmtree(work_dir, ignore_errors=True)
        else:
            print(f"[*] Giữ lại thư mục tạm để kiểm tra: {work_dir}")


# =============================================================================
# CLI
# =============================================================================

def main():
    parser = argparse.ArgumentParser(description="Tool tự động dịch + lồng tiếng + phụ đề video sang tiếng Việt")
    parser.add_argument("input_video", nargs="?", help="Đường dẫn video gốc")
    parser.add_argument("output_video", nargs="?", help="Đường dẫn video xuất ra")
    parser.add_argument("--voice", dest="voice_code", default=None, help="Mã giọng đọc Vbee (mặc định lấy từ .env)")
    parser.add_argument("--whisper-model", dest="whisper_model_size", default=None,
                         help="Kích cỡ model whisper: tiny/base/small/medium/large-v3 (mặc định: medium)")
    parser.add_argument("--no-burn-subs", dest="burn_subtitles", action="store_false",
                         help="Xuất phụ đề mềm thay vì in cứng lên hình")
    parser.add_argument("--keep-temp", action="store_true", help="Giữ lại file tạm để debug")
    parser.add_argument("--list-voices", action="store_true", help="Chỉ liệt kê giọng đọc Vbee khả dụng rồi thoát")
    parser.set_defaults(burn_subtitles=True)

    args = parser.parse_args()

    if args.list_voices:
        config.validate()
        voices = list_voices(language_code="vi-VN", limit=50)
        print(f"Tìm thấy {len(voices)} giọng đọc:\n")
        for v in voices:
            print(f"- {v['code']:<40} | {v['name']:<20} | {v['gender']:<6} | demo: {v['demo']}")
        return

    if not args.input_video or not args.output_video:
        parser.error("Cần truyền input_video và output_video (hoặc dùng --list-voices)")

    run_pipeline(
        input_video=args.input_video,
        output_video=args.output_video,
        voice_code=args.voice_code,
        whisper_model_size=args.whisper_model_size,
        burn_subtitles=args.burn_subtitles,
        keep_temp=args.keep_temp,
    )


if __name__ == "__main__":
    main()