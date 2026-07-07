"""
Pipeline hoàn chỉnh: Video gốc -> Video đã lồng tiếng Việt + phụ đề.

Chạy:
    python main.py input.mp4 output.mp4
    python main.py input.mp4 output.mp4 --voice sg_female_thaotrinh_full_48k-fhg --no-burn-subs
"""
import argparse
import shutil
import tempfile
from pathlib import Path

from tqdm import tqdm

from config import config
from transcribe import extract_audio, get_media_duration, transcribe_audio
from translate_gemini import translate_segments
from tts_vbee import synthesize_to_file
from audio_sync import get_audio_duration_s, stretch_audio_to_duration, build_dubbed_track
from subtitle_utils import write_srt
from build_video import mux_video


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
        # 1. Tách audio gốc
        print("[1/6] Đang tách audio từ video...")
        raw_audio_path = extract_audio(input_video, str(work_dir / "original_audio.wav"))
        total_duration = get_media_duration(input_video)

        # 2. Nhận diện giọng nói + timestamp
        print("[2/6] Đang nhận diện giọng nói gốc (whisper)...")
        segments, detected_lang = transcribe_audio(raw_audio_path, model_size=whisper_model_size)
        print(f"    -> Phát hiện {len(segments)} câu thoại, ngôn ngữ nguồn: {detected_lang}")

        if not segments:
            raise RuntimeError("Không nhận diện được lời thoại nào trong video.")

        # 3. Dịch sang tiếng Việt
        print("[3/6] Đang dịch sang tiếng Việt bằng Gemini...")
        segments = translate_segments(segments)

        # 4. Sinh giọng đọc AI cho từng câu + canh khớp thời lượng
        print("[4/6] Đang tạo giọng đọc AI (Vbee) và canh khớp thời lượng...")
        tts_dir = work_dir / "tts_segments"
        tts_dir.mkdir(exist_ok=True)

        segment_audio_paths = {}
        segments_timing = {}

        for seg in tqdm(segments, desc="    TTS từng câu"):
            target_duration = max(seg.end - seg.start, 0.3)  # tránh chia cho 0 với câu quá ngắn

            raw_tts_path = tts_dir / f"seg_{seg.id}_raw.wav"
            synthesize_to_file(seg.translated_text, str(raw_tts_path), voice_code=voice_code)

            # Ước lượng speed ban đầu dựa trên tỉ lệ độ dài audio / thời lượng mong muốn,
            # rồi tinh chỉnh chính xác bằng atempo ở bước sau.
            fitted_path = tts_dir / f"seg_{seg.id}_fitted.wav"
            stretch_audio_to_duration(str(raw_tts_path), str(fitted_path), target_duration)

            segment_audio_paths[seg.id] = str(fitted_path)
            segments_timing[seg.id] = (seg.start, seg.end)

        # 5. Ghép track audio lồng tiếng hoàn chỉnh + xuất phụ đề
        print("[5/6] Đang ghép audio lồng tiếng và xuất phụ đề...")
        dubbed_audio_path = build_dubbed_track(
            segment_audio_paths, segments_timing, total_duration,
            str(work_dir / "dubbed_audio.wav"),
        )
        srt_path = write_srt(segments, str(work_dir / "subtitle_vi.srt"))

        # 6. Merge vào video gốc
        print("[6/6] Đang ghép video hoàn chỉnh...")
        mux_video(input_video, dubbed_audio_path, srt_path, output_video, burn_subtitles=burn_subtitles)

        # Copy phụ đề .srt ra cạnh video output để tiện chỉnh sửa/tái sử dụng sau này
        final_srt_path = str(Path(output_video).with_suffix(".srt"))
        shutil.copy(srt_path, final_srt_path)

        print(f"\n✅ Hoàn tất! Video: {output_video}")
        print(f"✅ Phụ đề: {final_srt_path}")

    finally:
        if not keep_temp:
            shutil.rmtree(work_dir, ignore_errors=True)
        else:
            print(f"[*] Giữ lại thư mục tạm để kiểm tra: {work_dir}")


def main():
    parser = argparse.ArgumentParser(description="Tool tự động dịch + lồng tiếng + phụ đề video sang tiếng Việt")
    parser.add_argument("input_video", help="Đường dẫn video gốc")
    parser.add_argument("output_video", help="Đường dẫn video xuất ra")
    parser.add_argument("--voice", dest="voice_code", default=None, help="Mã giọng đọc Vbee (mặc định lấy từ .env)")
    parser.add_argument("--whisper-model", dest="whisper_model_size", default=None,
                         help="Kích cỡ model whisper: tiny/base/small/medium/large-v3 (mặc định: medium)")
    parser.add_argument("--no-burn-subs", dest="burn_subtitles", action="store_false",
                         help="Xuất phụ đề mềm thay vì in cứng lên hình")
    parser.add_argument("--keep-temp", action="store_true", help="Giữ lại file tạm để debug")
    parser.set_defaults(burn_subtitles=True)

    args = parser.parse_args()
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
