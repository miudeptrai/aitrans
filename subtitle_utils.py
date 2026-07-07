"""
Xuất phụ đề .srt tiếng Việt từ danh sách segment đã dịch.
"""
from transcribe import Segment


def _format_timestamp(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def write_srt(segments: list[Segment], out_path: str, use_translated: bool = True) -> str:
    lines = []
    for i, seg in enumerate(segments, start=1):
        text = seg.translated_text if use_translated else seg.text
        lines.append(str(i))
        lines.append(f"{_format_timestamp(seg.start)} --> {_format_timestamp(seg.end)}")
        lines.append(text)
        lines.append("")  # dòng trống ngăn cách

    with open(out_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return out_path
