import os
# Hardware Bypass MUST come before torch/unsloth imports
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''

import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
import time
import torch
import matplotlib.pyplot as plt
import numpy as np
from google import genai

import transformers
transformers.logging.set_verbosity_error()

from unsloth import FastLanguageModel

# Enable TF32 for extreme speed
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

print("🚀 Loading Benchmark Environments...")

# 1. Init Local Model
print("-> Initializing Local Unsloth LoRA...")
model_path = ".agents/skills/dravidian-order-translator/lora_model"
local_model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_path, 
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(local_model)

# 2. Init Gemini API
print("-> Initializing Gemini API Client...")
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Missing GEMINI_API_KEY environment variable. Set it before running this script.")
client = genai.Client(api_key=api_key)

# Test Queries (10 cases)
queries = [
    # 5 Add Orders
    "2 chicken biryani order",
    "eradu paneer pizza order maadi",
    "moonu masala dosa please",
    "oru chicken shawarma add pannunga",
    "4 butter naan beku",
    # 5 Delete Orders
    "cancel the dosa fast",
    "cancel my order totally",
    "delete the pizza from my order",
    "order cancel maadi",
    "cancel the biryani",
]

labels = [f"Q{i+1}" for i in range(10)]

local_latencies = []
gemini_latencies = []

print("✅ Systems Ready. Starting Unified Benchmark (10 Queries)...\n")

for i, query in enumerate(queries):
    print(f"--- Testing Query {i+1}/{len(queries)}: '{query}' ---")
    formatted_prompt = f"Instruction: Convert the following food command to strict JSON. Input: {query} Output: "
    
    # -----------------------
    # Local Evaluation
    # -----------------------
    inputs = tokenizer([formatted_prompt], return_tensors="pt").to("cuda")
    
    # Warmup Unsloth (if first iteration) to match
    if i == 0: _ = local_model.generate(**inputs, max_new_tokens=64, use_cache=True)
        
    start_t = time.time()
    outputs = local_model.generate(
        **inputs, 
        max_new_tokens=64, 
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id
    )
    _ = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    end_t = time.time()
    
    local_lat = (end_t - start_t) * 1000
    local_latencies.append(local_lat)
    
    # -----------------------
    # Gemini Evaluation
    # -----------------------
    gemini_lat = 0
    for attempt in range(6):
        try:
            # Warmup Gemini (if first iteration)
            if i == 0 and attempt == 0: _ = client.models.generate_content(model='gemini-2.0-flash-lite', contents=formatted_prompt)
            
            start_t2 = time.time()
            response = client.models.generate_content(
                model='gemini-2.0-flash-lite',
                contents=formatted_prompt
            )
            _ = response.text.strip()
            end_t2 = time.time()
            gemini_lat = (end_t2 - start_t2) * 1000
            break
        except Exception as e:
            err_str = str(e)
            if "RESOURCE_EXHAUSTED" in err_str or "429" in err_str:
                print(f"      [Cloud API Rate Limit] Wait 32s... | msg: {err_str[:80]}...")
                time.sleep(32)
            else:
                print(f"      [Cloud API Error] Retrying attempt {attempt+1}... ({e})")
                time.sleep(5)
    
    gemini_latencies.append(gemini_lat)
    
    print(f"   [Local]  {local_lat:.1f} ms")
    print(f"   [Gemini] {gemini_lat:.1f} ms\n")


# -----------------------
# Plotting Results
# -----------------------
print("📊 Generating Line Chart Visualization...")

x = np.arange(len(queries))

fig, ax = plt.subplots(figsize=(12, 6))

ax.plot(x, local_latencies, label='Local Edge Model (Unsloth)', marker='o', color='royalblue', linewidth=2, markersize=5)
ax.plot(x, gemini_latencies, label='Cloud API (Gemini 2.0 Flash Lite)', marker='s', color='darkorange', linewidth=2, markersize=5)

ax.set_ylabel('Latency (ms)')
ax.set_title('Inference Latency: Edge GPU vs Cloud API (10 Commands)')
ax.set_xticks(x)
ax.set_xticklabels(labels, rotation=45, ha='right')
ax.legend()
ax.grid(True, linestyle='--', alpha=0.6)

fig.tight_layout()
out_path = "latency_comparison.png"
plt.savefig(out_path, dpi=300)
print(f"✅ Success! Graph saved to {out_path}")
