"""
Bước 5: Canh khớp thời lượng từng đoạn giọng đọc AI với đoạn thoại gốc,
rồi ghép toàn bộ thành 1 track audio lồng tiếng hoàn chỉnh (đúng độ dài video gốc).
"""
import subprocess
from pathlib import Path

from pydub import AudioSegment


def get_audio_duration_s(path: str) -> float:
    return len(AudioSegment.from_file(path)) / 1000.0


def _atempo_filter_chain(factor: float) -> str:
    """
    ffmpeg 'atempo' chỉ nhận factor trong khoảng 0.5-2.0 mỗi lần.
    Với factor ngoài khoảng đó, phải chain nhiều atempo liên tiếp.
    """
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
    """
    Co giãn tốc độ audio (giữ nguyên cao độ giọng) để khớp đúng target_duration_s.
    Dùng cho bước tinh chỉnh sau khi đã thử tham số 'speed' của Vbee.
    """
    current_duration = get_audio_duration_s(in_path)
    if current_duration <= 0:
        raise ValueError(f"File audio rỗng hoặc lỗi: {in_path}")

    factor = current_duration / target_duration_s  # >1 nghĩa là cần đọc nhanh hơn (tempo tăng)
    factor = max(0.4, min(3.0, factor))  # giới hạn an toàn để giọng không bị méo quá mức

    tempo_chain = _atempo_filter_chain(factor)
    cmd = [
        "ffmpeg", "-y", "-i", in_path,
        "-filter:a", tempo_chain,
        out_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Lỗi chỉnh tốc độ audio bằng ffmpeg:\n{result.stderr}")
    return out_path


def build_dubbed_track(
    segment_audio_paths: dict[int, str],
    segments_timing: dict[int, tuple[float, float]],
    total_duration_s: float,
    output_path: str,
) -> str:
    """
    Đặt từng đoạn audio đã lồng tiếng vào đúng vị trí thời gian (start) trên 1 track nền im lặng
    có độ dài bằng đúng video gốc, rồi xuất ra file audio cuối cùng.

    segment_audio_paths: {segment_id: đường dẫn file audio đã canh khớp thời lượng}
    segments_timing: {segment_id: (start_s, end_s)} theo timeline video gốc
    """
    canvas = AudioSegment.silent(duration=int(total_duration_s * 1000) + 500)

    for seg_id, audio_path in segment_audio_paths.items():
        start_s, _ = segments_timing[seg_id]
        clip = AudioSegment.from_file(audio_path)
        canvas = canvas.overlay(clip, position=int(start_s * 1000))

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    fmt = Path(output_path).suffix.lstrip(".") or "wav"
    canvas.export(output_path, format=fmt)
    return output_path
