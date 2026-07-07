"""
Bước 1 & 2: Tách audio từ video gốc + nhận diện giọng nói (Speech-to-Text)
kèm timestamp cho từng câu, dùng faster-whisper (chạy local, miễn phí).
"""
import subprocess
from dataclasses import dataclass, asdict
from pathlib import Path

from config import config


@dataclass
class Segment:
    id: int
    start: float  # giây
    end: float    # giây
    text: str     # văn bản gốc (ngôn ngữ nguồn)
    translated_text: str = ""  # sẽ được điền ở bước dịch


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


def transcribe_audio(audio_path: str, model_size: str = None) -> tuple[list[Segment], str]:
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

    # vad_filter=True giúp bỏ khoảng lặng, tách câu tự nhiên hơn
    raw_segments, info = model.transcribe(audio_path, vad_filter=True)

    segments = []
    for i, seg in enumerate(raw_segments):
        text = seg.text.strip()
        if not text:
            continue
        segments.append(Segment(id=i, start=seg.start, end=seg.end, text=text))

    return segments, info.language


def segments_to_dicts(segments: list[Segment]) -> list[dict]:
    return [asdict(s) for s in segments]
