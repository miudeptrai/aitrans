"""
Bước 3: Dịch từng câu (segment) sang tiếng Việt bằng Gemini API.
Dịch theo lô (batch) để giữ ngữ cảnh xuyên suốt và tiết kiệm số lượt gọi API,
nhưng vẫn map lại đúng theo "id" để không lệch thứ tự.
"""
import json
from google import genai
from google.genai import types

from config import config
from transcribe import Segment

BATCH_SIZE = 25  # số câu mỗi lần gọi Gemini, có thể tăng/giảm tuỳ độ dài video

DEFAULT_STYLE_HINT = (
    "Văn phong tự nhiên, gần gũi, ấm áp, phù hợp video mạng xã hội về "
    "chủ đề triết lý sống, kỹ năng mềm. Giữ đúng ý nghĩa gốc, không dịch "
    "máy móc từng chữ, ưu tiên câu văn mượt mà khi đọc thành tiếng."
)


def _build_prompt(batch: list[Segment], style_hint: str) -> str:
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


def _call_gemini(prompt: str, client: genai.Client) -> list[dict]:
    response = client.models.generate_content(
        model=config.GEMINI_MODEL,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_mime_type="application/json",
            temperature=0.3,
        ),
    )
    text = response.text.strip()
    # phòng khi model vẫn bọc ```json ... ```
    text = text.replace("```json", "").replace("```", "").strip()
    return json.loads(text)


def translate_segments(
    segments: list[Segment],
    style_hint: str = DEFAULT_STYLE_HINT,
    batch_size: int = BATCH_SIZE,
) -> list[Segment]:
    """Dịch toàn bộ segments sang tiếng Việt, trả về segments đã có translated_text."""
    if not config.GEMINI_API_KEY:
        raise EnvironmentError("Thiếu GEMINI_API_KEY trong .env")

    client = genai.Client(api_key=config.GEMINI_API_KEY)
    by_id = {s.id: s for s in segments}

    for start in range(0, len(segments), batch_size):
        batch = segments[start:start + batch_size]
        prompt = _build_prompt(batch, style_hint)

        try:
            translated_items = _call_gemini(prompt, client)
        except (json.JSONDecodeError, Exception) as e:
            raise RuntimeError(
                f"Lỗi dịch batch bắt đầu tại segment {batch[0].id}: {e}"
            )

        for item in translated_items:
            seg_id = item.get("id")
            if seg_id in by_id:
                by_id[seg_id].translated_text = item.get("translated", "").strip()

    # Kiểm tra segment nào chưa được dịch (phòng lỗi model bỏ sót)
    missing = [s.id for s in segments if not s.translated_text]
    if missing:
        raise RuntimeError(f"Các segment sau chưa được dịch: {missing}. Hãy thử lại hoặc giảm batch_size.")

    return segments
