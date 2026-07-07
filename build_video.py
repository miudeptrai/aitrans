"""
Bước 6: Ghép audio lồng tiếng + phụ đề vào video gốc.
Hỗ trợ 2 chế độ:
- burn_subtitles=True  -> phụ đề cứng (in đè lên hình), phù hợp đăng Facebook/TikTok
                          vì đa số người xem không bật tiếng/không bật CC.
- burn_subtitles=False -> phụ đề mềm (soft subtitle track), người xem có thể tắt/bật.
"""
import subprocess


def mux_video(
    original_video: str,
    dubbed_audio: str,
    srt_path: str,
    output_path: str,
    burn_subtitles: bool = True,
) -> str:
    if burn_subtitles:
        # subtitles filter cần đường dẫn srt không chứa ký tự đặc biệt gây lỗi escape trên ffmpeg
        escaped_srt = srt_path.replace(":", r"\:")
        cmd = [
            "ffmpeg", "-y",
            "-i", original_video,
            "-i", dubbed_audio,
            "-filter_complex", f"[0:v]subtitles='{escaped_srt}'[v]",
            "-map", "[v]",
            "-map", "1:a",
            "-c:v", "libx264",
            "-c:a", "aac",
            "-shortest",
            output_path,
        ]
    else:
        cmd = [
            "ffmpeg", "-y",
            "-i", original_video,
            "-i", dubbed_audio,
            "-i", srt_path,
            "-map", "0:v",
            "-map", "1:a",
            "-map", "2:s",
            "-c:v", "copy",
            "-c:a", "aac",
            "-c:s", "mov_text",
            "-shortest",
            output_path,
        ]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"Lỗi ghép video cuối cùng bằng ffmpeg:\n{result.stderr}")
    return output_path
