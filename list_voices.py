"""
Tiện ích nhỏ: liệt kê giọng đọc tiếng Việt khả dụng trên Vbee để chọn voiceCode.
Chạy: python list_voices.py
"""
from config import config
from tts_vbee import list_voices

if __name__ == "__main__":
    config.validate()
    voices = list_voices(language_code="vi-VN", limit=50)
    print(f"Tìm thấy {len(voices)} giọng đọc:\n")
    for v in voices:
        print(f"- {v['code']:<40} | {v['name']:<20} | {v['gender']:<6} | demo: {v['demo']}")
