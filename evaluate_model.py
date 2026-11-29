import os
# 1. SET THE HARDWARE BYPASS FIRST
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''

import json
import re
import torch
import warnings
warnings.filterwarnings('ignore', category=FutureWarning)
import transformers
transformers.logging.set_verbosity_error()
from sklearn.metrics import confusion_matrix
from unsloth import FastLanguageModel

# 2. Enable NVIDIA TF32 for extreme speed
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

print("🚀 Loading Evaluator Environment...")

model_path = ".agents/skills/dravidian-order-translator/lora_model"
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_path, 
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)

# 3. The Ground Truth Test Set (Aligned with trained intents: place_order, get_price, search)
test_set = [
    {"input": "2 Chicken Biryani order from rest_001", "true_json": {"intent": "place_order", "restaurant_id": "rest_001", "item": "Chicken Biryani", "quantity": 2}, "true_intent": "place_order"},
    {"input": "Eradu Farmhouse Pizza order maadi from rest_002", "true_json": {"intent": "place_order", "restaurant_id": "rest_002", "item": "Farmhouse Pizza", "quantity": 2}, "true_intent": "place_order"},
    {"input": "rest_001 alli Masala Dosa rate eshtu?", "true_json": {"intent": "get_price", "restaurant_id": "rest_001", "item": "Masala Dosa"}, "true_intent": "get_price"},
    {"input": "rest_003 la Butter Naan price evvalo?", "true_json": {"intent": "get_price", "restaurant_id": "rest_003", "item": "Butter Naan"}, "true_intent": "get_price"},
    {"input": "rest_003 il Chicken Shawarma undo?", "true_json": {"intent": "search", "restaurant_id": "rest_003", "item": "Chicken Shawarma"}, "true_intent": "search"},
    {"input": "Penne Arrabiata kedaikuma rest_002 le?", "true_json": {"intent": "search", "restaurant_id": "rest_002", "item": "Penne Arrabiata"}, "true_intent": "search"},
]

print(f"✅ Environment Ready. Evaluating {len(test_set)} unseen test cases...\n")

# 4. Prompt Template (Matches eval_data/train_llama.py)
prompt_template = "Instruction: Convert the following food command to strict JSON. Input: {} Output: "

exact_matches = 0
y_true = []
y_pred = []

for i, test_case in enumerate(test_set):
    prompt = prompt_template.format(test_case['input'])
    inputs = tokenizer([prompt], return_tensors="pt").to("cuda")
    
    outputs = model.generate(
        **inputs, 
        max_new_tokens=64, 
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id
    )
    
    res_text = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    generated_part = res_text[len(prompt):].strip()
    
    print(f"--- Test Case {i+1} ---")
    print(f"Input: {test_case['input']}")
    print(f"Raw Output: {generated_part}\n")
    
    # 5. Robust Regex JSON Extraction
    try:
        match = re.search(r'\{.*?\}', generated_part, re.DOTALL)
        if match:
            pred_json = json.loads(match.group(0))
            pred_intent = pred_json.get("intent", "unknown")
        else:
            pred_json = {}
            pred_intent = "parse_error"
    except Exception as e:
        pred_json = {}
        pred_intent = "parse_error"

    y_true.append(test_case['true_intent'])
    y_pred.append(pred_intent)
    
    if pred_json == test_case['true_json']:
        exact_matches += 1

# 6. Calculate Metrics
emr_score = (exact_matches / len(test_set)) * 100
labels = ["place_order", "get_price", "search"]
cm = confusion_matrix(y_true, y_pred, labels=labels)

print("=" * 40)
print("📊 FINAL RESEARCH METRICS")
print("=" * 40)
print(f"🎯 Exact Match Rate (EMR): {emr_score:.1f}% ({exact_matches}/{len(test_set)} perfect JSONs)")
print("-" * 40)
print("🧠 INTENT CONFUSION MATRIX")
print(f"{'':<15} | {'Pred: Order':<12} | {'Pred: Price':<12} | {'Pred: Search':<12}")
print("-" * 60)
for i, label in enumerate(labels):
    print(f"True: {label:<9} | {cm[i][0]:<12} | {cm[i][1]:<12} | {cm[i][2]:<12}")
print("=" * 40)