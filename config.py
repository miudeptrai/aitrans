"""
Cấu hình chung cho pipeline: đọc biến môi trường từ file .env
"""
import os
from dotenv import load_dotenv

load_dotenv()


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
    WHISPER_MODEL_SIZE = os.getenv("WHISPER_MODEL_SIZE", "medium")  # tiny/base/small/medium/large-v3
    WHISPER_DEVICE = os.getenv("WHISPER_DEVICE", "cpu")  # "cuda" nếu có GPU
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
                f"Hãy copy .env.example thành .env và điền đầy đủ."
            )


config = Config()
