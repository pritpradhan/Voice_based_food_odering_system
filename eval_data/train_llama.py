import os
from pathlib import Path
# Fix the memory allocation warning
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''

# UNSLOTH MUST BE FIRST
from unsloth import FastLanguageModel, is_bfloat16_supported

import torch
from datasets import load_dataset
from trl import SFTTrainer
from transformers import TrainingArguments

# 1. Configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
max_seq_length = 2048 
model_name = "unsloth/llama-3-8b-Instruct"
dataset_path = str(PROJECT_ROOT / "eval_data" / "dravidian_dataset.jsonl")
output_dir = str(PROJECT_ROOT / ".agents" / "skills" / "dravidian-order-translator" / "lora_model")

print("🚀 Booting Unsloth Training Pipeline...")

# 2. Load Base Model and Tokenizer
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name = model_name,
    max_seq_length = max_seq_length,
    dtype = None,
    load_in_4bit = True,
)

# 3. Inject LoRA Adapters
model = FastLanguageModel.get_peft_model(
    model,
    r = 16, 
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj",
                      "gate_proj", "up_proj", "down_proj",],
    lora_alpha = 16,
    lora_dropout = 0,
    bias = "none",
    use_gradient_checkpointing = "unsloth",
    random_state = 3407,
)

# 4. Format Dataset
prompt_template = "Instruction: Convert the following food command to strict JSON. Input: {} Output: {}"
EOS_TOKEN = tokenizer.eos_token

def formatting_prompts_func(examples):
    inputs = examples["input"]
    outputs = examples["output"]
    texts = []
    for input_text, output_text in zip(inputs, outputs):
        text = prompt_template.format(input_text, output_text) + EOS_TOKEN
        texts.append(text)
    return { "text" : texts, }

print("📊 Loading and Formatting Dataset...")
dataset = load_dataset("json", data_files=dataset_path, split="train")
dataset = dataset.map(formatting_prompts_func, batched = True,)

# 5. Configure Trainer
trainer = SFTTrainer(
    model = model,
    tokenizer = tokenizer,
    train_dataset = dataset,
    dataset_text_field = "text",
    max_seq_length = max_seq_length,
    dataset_num_proc = 2,
    packing = False,
    args = TrainingArguments(
        per_device_train_batch_size = 2,
        gradient_accumulation_steps = 4,
        warmup_steps = 5,
        max_steps = 60, 
        learning_rate = 2e-4,
        fp16 = not is_bfloat16_supported(),
        bf16 = is_bfloat16_supported(),
        logging_steps = 1,
        optim = "adamw_8bit",
        weight_decay = 0.01,
        lr_scheduler_type = "linear",
        seed = 3407,
        output_dir = "outputs",
    ),
)

# 6. Execute Training
print("🔥 Starting GPU Training...")
trainer_stats = trainer.train()

# 7. Save Weights
print(f"💾 Saving LoRA adapters to {output_dir}...")
model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print("✅ Training Complete.")
