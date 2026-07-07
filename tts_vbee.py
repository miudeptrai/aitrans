"""
Bước 4: Sinh giọng đọc AI tiếng Việt bằng Vbee TTS (Batch API).

Ghi chú quan trọng theo tài liệu Vbee (api-docs.vbee.vn):
- Batch API bắt buộc tham số "webhookUrl" trong body, nhưng ở đây ta KHÔNG dựng
  webhook server, mà chủ động polling qua "Get Request" endpoint để lấy kết quả.
  Vì vậy chỉ cần truyền một URL hợp lệ bất kỳ (dummy) là API vẫn chấp nhận request.
- audioLink trả về chỉ tồn tại 3 phút kể từ khi Get Request trả COMPLETED,
  nên phải tải file về ngay, không được trì hoãn.
"""
import time
import requests

from config import config

DUMMY_WEBHOOK = "https://example.com/webhook"  # xem ghi chú ở trên


class VbeeError(Exception):
    pass


def _headers() -> dict:
    return {
        "Authorization": f"Bearer {config.VBEE_TOKEN}",
        "App-Id": config.VBEE_APP_ID,
        "Content-Type": "application/json",
    }


def list_voices(language_code: str = "vi-VN", limit: int = 50) -> list[dict]:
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


def submit_tts_request(
    text: str,
    voice_code: str = None,
    speed: float = 1.0,
    output_format: str = "wav",
) -> str:
    """Gửi 1 yêu cầu tạo giọng đọc, trả về requestId để polling."""
    voice_code = voice_code or config.VBEE_VOICE_CODE
    speed = max(0.25, min(1.9, speed))  # giới hạn theo spec của Vbee

    body = {
        "text": text,
        "voiceCode": voice_code,
        "mode": "async",
        "outputFormat": output_format,
        "bitrate": 128,
        "speed": speed,
        "webhookUrl": DUMMY_WEBHOOK,
    }
    resp = requests.post(config.VBEE_TTS_URL, headers=_headers(), json=body, timeout=30)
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
        resp = requests.get(url, headers=_headers(), timeout=30)
        if resp.status_code not in (200, 201):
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


def synthesize_to_file(
    text: str,
    out_path: str,
    voice_code: str = None,
    speed: float = 1.0,
    output_format: str = "wav",
) -> str:
    """Hàm tiện ích: submit + poll + download trong 1 lần gọi cho 1 đoạn text."""
    request_id = submit_tts_request(text, voice_code=voice_code, speed=speed, output_format=output_format)
    audio_link = poll_tts_result(request_id)
    return download_audio(audio_link, out_path)
