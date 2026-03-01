import os
import argparse
from dotenv import load_dotenv
from openai import OpenAI

parser = argparse.ArgumentParser(description="Пример: принять текстовый промпт из командной строки")
parser.add_argument("prompt", help="Текстовый промпт (обязательно). Если содержит пробелы — возьми в кавычки.")
args, prompt = parser.parse_known_args()


load_dotenv()
client = OpenAI(
    base_url="https://llm.rebrainme.study",
    api_key=os.getenv("OPENAI_API_KEY")
)


response = client.chat.completions.create(
    model="gemini-2.5-flash",
    messages=[
        {"role": "user", "content": f"{args.prompt}"}
    ]
)

# 1. Извлекаем ответ
content = response.choices[0].message.content

print(content)
