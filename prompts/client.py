import os
from dotenv import load_dotenv

from openai import OpenAI

client = OpenAI(
    api_key=os.getenv("REBRAIN_API_KEY"),
    base_url="https://llm.rebrainme.study"
)

# Описываем JSON-схему для ответа
json_schema = {
    "name": "logs_extraction",
    "strict": True,
    "schema": {
        "type": "object",
        "properties": {
            "service_name": {"type": ["string", "null"]},
            "error_code": {"type": ["number"], "description": "Код ошибки, укажи 0 если кода нет"},
            "severity": {"type": ["string"], "description": "Один из трех уровней важности лога: CRITICAL | WARNING | INFO"},
            "message": {"type": ["string"], "description": "Тело лога"}
        },
        "required": ["service_name", "error_code", "severity", "message"],
        "additionalProperties": False
    }
}

system_prompt = """
Role: Ты — парсер логов. Извлекай информацию точно.
Task: Принимай на вход строку с логов и отдавай на выход JSON с информацией о логе.
Constraints: Отвечай JSON кодом без дополнительного текста.
Examples:
1)
!!! FATAL_ERR !!! Kafka broker kafka-02 unreachable. Immediate investigation required!
=>
{"service_name": "kafka-02", "error_code": 0, "severity": "CRITICAL", "message": "Kafka broker kafka-02 unreachable. Immediate investigation required!"}
2)
[JUST_INFO] Cron job cleanup_temp_files completed.
=>
{"service_name": "cleanup_temp_files", "error_code": 0, "severity": "INFO", "message": "Cron job cleanup_temp_files completed."}
3)
[2026-03-02 12:01:14] AUTH_GATEWAY: Token validation failed for user_id=4821. Error code: 403.
=>
{"service_name": "AUTH_GATEWAY", "error_code": 403, "severity": "WARNING", "message": "Token validation failed for user_id=4821. Error code: 403."}
"""

with open("logs.txt", "r", encoding="utf-8") as f:
    for log in f:

        response = client.chat.completions.create(
            model="gemini-2.5-flash", # Structured Outputs лучше всего работают на последних моделях
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": log}
            ],
            response_format={
                "type": "json_schema",
                "json_schema": json_schema
            },
            temperature=0
        )

        # Извлекаем результат
        extracted_data = response.choices[0].message.content
        print(extracted_data)