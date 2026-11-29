import os
# 1. FIX THE MIG MEMORY ALLOCATION ISSUE
os.environ['PYTORCH_CUDA_ALLOC_CONF'] = ''

# 2. UNSLOTH MUST BE FIRST
from unsloth import FastLanguageModel

import gradio as gr
import whisper
import torch
import re
import warnings

warnings.filterwarnings("ignore")

print("🚀 Booting Live Demo Server...")

# 3. PRE-LOAD MODELS 
print("📡 Loading Whisper Base...")
audio_model = whisper.load_model("base")

print("🧠 Loading Dravidian LoRA Brain...")
model_path = ".agents/skills/dravidian-order-translator/lora_model"
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name=model_path, 
    max_seq_length=2048,
    dtype=None,
    load_in_4bit=True,
)
FastLanguageModel.for_inference(model)
print("✅ Models Locked and Loaded. Ready for Voice.")

# 4. THE INFERENCE FUNCTION
def process_live_voice(audio_filepath):
    if not audio_filepath:
        return "No audio detected.", "{}"
        
    # STT
    transcription = audio_model.transcribe(
        audio_filepath, 
        language="en",
        initial_prompt="Eradu paneer pizza order maadi from rest_002. Meghana foods la chicken biryani price evvalo? Empire restaurant il veg burger undo?"
    )
    user_text = transcription["text"].strip()

    # NLU (matches the training prompt format in eval_data/train_llama.py)
    prompt_template = f"Instruction: Convert the following food command to strict JSON. Input: {user_text} Output: "
    inputs = tokenizer([prompt_template], return_tensors="pt").to("cuda")
    
    outputs = model.generate(
        **inputs, 
        max_new_tokens=64, 
        use_cache=True,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=[tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|eot_id|>")],
        do_sample=False,
    )
    res = tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]
    generated_part = res[len(prompt_template):].strip()

    # JSON Extraction
    match = re.search(r'\{.*?\}', generated_part, re.DOTALL)
    final_json = match.group(0) if match else '{"error": "Failed to parse intent"}'
    
    return user_text, final_json

# 5. THE FRONTEND UI
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎙️ Dravidian Edge-Cloud Architecture Live Demo")
    gr.Markdown("Speak your code-mixed Kannada, Tamil, or Malayalam food order directly into the microphone.")
    
    with gr.Row():
        with gr.Column():
            audio_input = gr.Audio(sources=["microphone"], type="filepath", label="Voice Input")
            submit_btn = gr.Button("Process Order", variant="primary")
            
        with gr.Column():
            transcript_output = gr.Textbox(label="1. Edge Ear (Whisper Transcript)", interactive=False)
            json_output = gr.JSON(label="2. Edge Brain (LLaMA Intent Extraction)")

    submit_btn.click(
        fn=process_live_voice,
        inputs=audio_input,
        outputs=[transcript_output, json_output]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860)
