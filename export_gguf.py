import os
# 1. SET THE HARDWARE BYPASS FIRST
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''

# 2. IMPORT UNSLOTH SECOND
from unsloth import FastLanguageModel

print("🚀 Booting Unsloth GGUF Exporter...")

model_path = ".agents/skills/dravidian-order-translator/lora_model"
export_path = ".agents/skills/dravidian-order-translator/gguf_model"

# 3. Load the model and adapters
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_path, 
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

# 4. Fuse and Export to GGUF
print("⚙️ Fusing LoRA adapters and compiling to Q4_K_M GGUF format...")
print("⏳ This will take 2-5 minutes. Please wait...")

model.save_pretrained_gguf(
    export_path, 
    tokenizer, 
    quantization_method="q4_k_m"
)

print(f"✅ GGUF Export Complete! Saved to: {export_path}")