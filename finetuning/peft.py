import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    BitsAndBytesConfig
)
from trl import SFTTrainer
from peft import LoraConfig

# 1. Настройки модели
# Берём что-то серьёзное. Qwen 2.5 7B или Llama 3.1 8B.
# На H200 можно взять даже Qwen2.5-32B-Instruct.
MODEL_NAME = "Qwen/Qwen2.5-7B-Instruct"

# 2. Оптимизация под H200 (Hopper Architecture)
# Убираем 4-bit квантизацию для 7B модели на H200.
# 141GB памяти хватит, чтобы загрузить её в BF16 целиком. Это даст лучшее качество и скорость.
# Если захочешь Llama-3-70B — тогда раскомментируй bitsandbytes.

bnb_config = None
# bnb_config = BitsAndBytesConfig( ... ) # Раскомментируй только для моделей 70B+

# 3. Загрузка модели с Flash Attention 2
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    quantization_config=bnb_config,
    torch_dtype=torch.bfloat16,       # Используем BFloat16 (родной формат для H200)
    # attn_implementation="flash_attention_2", # Включаем аппаратное ускорение Attention
    device_map="auto"
)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.padding_side = "right" # Для SFTTrainer с packing=False нужен right

# Qwen и Llama 3 обычно имеют корректный pad_token, но на всякий случай:
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

# 4. Конфигурация LoRA (Прокачанная)
peft_config = LoraConfig(
    r=64,                # Увеличили ранг. H200 это переварит легко.
    lora_alpha=128,      # Alpha обычно = r * 2
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
    # Самое важное: учим ВСЕ линейные слои, а не только attention.
    # Это даёт модели гораздо больше гибкости.
    target_modules="all-linear"
)

# 5. Загружаем наш dataset
dataset = load_dataset("json", data_files="pirate_dataset.jsonl", split="train")

# Функция для применения шаблона модели (Qwen/Llama имеют свои теги)
def formatting_prompts_func(examples):
    # Извлекаем поле messages
    convos = examples["messages"]

    # --- БЛОК ПРОВЕРКИ ТИПА ---
    # Если convos — это список словарей (например, [{'role': 'user', ...}]),
    # значит, нам пришёл ОДИН пример, а не батч.
    if isinstance(convos, list) and len(convos) > 0 and isinstance(convos[0], dict):
        # Оборачиваем его в список, чтобы логика ниже сработала как для батча из 1 элемента
        convos = [convos]
    # --------------------------

    texts = []
    for messages in convos:
        # Теперь messages — это всегда список словарей (целый диалог)
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
        texts.append(text)

    return texts

# 6. Параметры обучения (Training Arguments)
training_args = TrainingArguments(
    output_dir="./qwen_pirate_v1",
    num_train_epochs=3,              # Реальное обучение требует эпох
    per_device_train_batch_size=16,  # На H200 поднимаем батч! (было 4)
    gradient_accumulation_steps=1,   # Можно увеличить, если не влезает в память
    learning_rate=2e-4,
    weight_decay=0.01,
    bf16=True,                       # Включаем BF16 вместо FP16
    tf32=True,                       # Включаем TF32 для ускорения матричных операций на NVIDIA
    logging_steps=5,
    max_steps=-1,                    # -1 значит "ехать по эпохам", а не по шагам
    save_strategy="epoch",
    optim="adamw_torch_fused",       # Оптимизированный фьюз-оптимайзер
    report_to="none"                 # Или "wandb" если есть аккаунт
)

# 7. Инициализация SFTTrainer
trainer = SFTTrainer(
    model=model,
    train_dataset=dataset,
    peft_config=peft_config,
    formatting_func=formatting_prompts_func,
    args=training_args,
)

print(f"Старт обучения на {torch.cuda.get_device_name(0)}")
trainer.train()

# Сохранение
trainer.save_model("./qwen_pirate_final")
print("Готово! Адаптеры сохранены.")