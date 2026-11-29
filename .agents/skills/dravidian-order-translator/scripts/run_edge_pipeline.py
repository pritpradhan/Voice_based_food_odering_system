import sys
import json
import re
import warnings
from pathlib import Path
import whisper
import torch
from unsloth import FastLanguageModel

# Suppress warnings so they don't corrupt stdout
warnings.filterwarnings("ignore")

def process_audio_order(audio_path):
    print(f"[EDGE LOG] Initiating Sensory Pipeline for: {audio_path}", file=sys.stderr)
    
    # 1. THE EAR: Whisper STT
    print("[EDGE LOG] Loading Whisper base model...", file=sys.stderr)
    audio_model = whisper.load_model("base")
    
    print("[EDGE LOG] Transcribing audio...", file=sys.stderr)
    transcription = audio_model.transcribe(audio_path)
    user_text = transcription["text"].strip()
    print(f"[EDGE LOG] Transcript: '{user_text}'", file=sys.stderr)

    # 2. THE BRAIN: LLaMA + Your Trained LoRA
    print("[EDGE LOG] Loading fine-tuned Dravidian LoRA model...", file=sys.stderr)
    max_seq_length = 2048
    
    # Pointing EXACTLY to the brain tissue you just trained!
    model_path = str(Path(__file__).resolve().parent.parent / "lora_model")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_path, 
        max_seq_length = max_seq_length,
        dtype = None,
        load_in_4bit = True,
    )
    
    # CRITICAL: Tell Unsloth to shut off training mechanics for 2x faster speed
    FastLanguageModel.for_inference(model)

    # Must match our training dataset template perfectly
    prompt_template = f"Instruction: Convert the following food command to strict JSON. Input: {user_text} Output: "
    inputs = tokenizer([prompt_template], return_tensors="pt").to("cuda")

    print("[EDGE LOG] Running local inference...", file=sys.stderr)
    outputs = model.generate(**inputs, max_new_tokens=64, use_cache=True)
    res = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    generated_part = res[len(prompt_template):].strip()

    # 3. FORMATTING: Extracting the strict JSON payload
    match = re.search(r'\{.*?\}', generated_part, re.DOTALL)
    if match:
        # Print STRICTLY to stdout for the Antigravity Orchestrator to catch
        print(match.group(0)) 
    else:
        print('{"error": "Failed to parse intent from audio"}')

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print('{"error": "No audio file provided"}')
        sys.exit(1)
        
    target_audio = sys.argv[1]
    process_audio_order(target_audio)
