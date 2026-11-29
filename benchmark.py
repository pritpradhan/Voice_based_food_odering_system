import os
# 1. SET THE HARDWARE BYPASS FIRST
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''

# 2. NOW WE CAN IMPORT EVERYTHING ELSE
import time
import torch
from unsloth import FastLanguageModel

# 3. Enable NVIDIA TF32 for extreme speed
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

print("🚀 Loading Optimized PyTorch Benchmark Environment...")

model_path = ".agents/skills/dravidian-order-translator/lora_model"
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_path, 
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)

# Critical Unsloth Inference Optimization
FastLanguageModel.for_inference(model)

print("✅ Environment Ready. Running Benchmarks...\n")

test_string = "2 Chicken Biryani Order"
formatted_prompt = f"Instruction: Convert the following food command to strict JSON. Input: {test_string} Output: "
inputs = tokenizer([formatted_prompt], return_tensors="pt").to("cuda")

# Warmup run (Mandatory to initialize CUDA memory graphs)
_ = model.generate(**inputs, max_new_tokens=64, use_cache=True)

print("-" * 40)
print("📊 BENCHMARK 1: NLU Intent Extraction (Brain - Optimized PyTorch)")

start_time = time.time()
outputs = model.generate(
    **inputs, 
    max_new_tokens=64, 
    use_cache=True, # Critical for speed
    pad_token_id=tokenizer.eos_token_id # Prevents logging overhead
)
res = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
end_time = time.time()

brain_latency = (end_time - start_time) * 1000
print(f"Input: '{test_string}'")
print(f"Output Tokens Generated: {len(outputs[0])}")
print(f"⏱️ Latency: {brain_latency:.2f} ms")
print("-" * 40)