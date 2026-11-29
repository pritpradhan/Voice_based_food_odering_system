# Dravidian Voice-to-MCP Food Ordering Pipeline

A **Hybrid Edge-Cloud Voice Architecture** that transcribes code-mixed **Kannada, Tamil, Malayalam, and English** food commands locally on an edge GPU, extracts strict JSON intents using a 4-bit QLoRA fine-tuned **Llama 3 8B Instruct** model, and executes restaurant actions against a **FastMCP** mock Zomato backend.

## Architecture

```text
Voice / Audio Input
  └─▶ Edge Ear   : OpenAI Whisper (base) STT
        └─▶ Edge Brain : 4-bit QLoRA Llama-3-8B-Instruct (Unsloth)
              └─▶ Strict JSON Intent (place_order | get_price | search)
                    └─▶ Orchestrator Agent ─▶ FastMCP Server (Shadow Zomato Backend)
```

### Supported Intents & Languages
* **Languages:** Code-mixed Kannada, Tamil, Malayalam, and English (e.g., *"Eradu Farmhouse Pizza order maadi from rest_002"*, *"Meghana foods la chicken biryani price evvalo?"*, *"rest_003 il Chicken Shawarma undo?"*).
* **Intents:** `place_order`, `get_price`, `search`.

---

## Repository Structure

```text
.
├── .agents/skills/dravidian-order-translator/
│   ├── SKILL.md                          # Agent skill instructions for Edge-to-MCP routing
│   └── scripts/run_edge_pipeline.py      # Local Whisper + LoRA CLI returning JSON on stdout
├── eval_data/
│   ├── dravidian_dataset.jsonl           # 415 code-mixed training pairs (JSONL)
│   ├── generate_synthetic_data.py        # Synthetic Kannada/Tamil/Malayalam data generator
│   ├── append_english_data.py            # Out-of-distribution English data generator
│   └── train_llama.py                    # Unsloth 4-bit QLoRA fine-tuning script
├── shadow_backend/
│   └── mock_zomato.py                    # FastMCP mock Zomato server (Bengaluru restaurants)
├── export_gguf.py                        # Fuse LoRA adapters and export Q4_K_M GGUF
├── live_demo.py                          # Gradio microphone web UI (Whisper + LoRA)
├── evaluate_model.py                     # Exact Match Rate (EMR) & confusion matrix eval
├── benchmark.py                          # Local Unsloth edge latency benchmark
├── gemini_benchmark.py                   # Cloud Gemini 2.5 Flash latency benchmark
├── compare_benchmark.py                  # Head-to-head local GPU vs. Gemini API benchmark
├── latency_comparison.png                # Edge GPU vs. Cloud API latency chart
├── requirements.txt
└── .env.example
```

---

## Prerequisites

* **Edge ML scripts** (`train_llama.py`, `evaluate_model.py`, `live_demo.py`, `export_gguf.py`, `benchmark.py`, `compare_benchmark.py`, `run_edge_pipeline.py`) require an **NVIDIA CUDA GPU** (Linux/Windows) for Unsloth 4-bit inference/training.
* **Mock MCP backend & dataset scripts** (`shadow_backend/mock_zomato.py`, `eval_data/generate_synthetic_data.py`, `eval_data/append_english_data.py`) run on any OS (macOS, Linux, Windows).

### Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

For cloud Gemini benchmarks, copy `.env.example` and export your API key:

```bash
export GEMINI_API_KEY="your_gemini_api_key_here"
```

---

## Usage

### 1. Generate Data & Fine-Tune Llama 3 8B (4-bit QLoRA)
```bash
# Optional: append more synthetic Dravidian or English rows
python eval_data/generate_synthetic_data.py
python eval_data/append_english_data.py

# Train 4-bit QLoRA adapters (saves to .agents/skills/dravidian-order-translator/lora_model)
python eval_data/train_llama.py

# Optional: fuse and export Q4_K_M GGUF for Ollama / llama.cpp
python export_gguf.py
```

> **Note on Model Weights:** Trained LoRA checkpoints and GGUF files are excluded from Git via `.gitignore` due to GitHub's 100 MB file size limit. Run `eval_data/train_llama.py` to reproduce them (or host them on Hugging Face Hub).

### 2. Run the Mock Zomato FastMCP Server
```bash
python shadow_backend/mock_zomato.py
```

### 3. Run the Edge Audio CLI Pipeline
```bash
python .agents/skills/dravidian-order-translator/scripts/run_edge_pipeline.py path/to/audio.wav
```

### 4. Launch the Live Gradio Voice Demo
```bash
python live_demo.py
# Opens on http://0.0.0.0:7860
```

### 5. Evaluate & Benchmark Latency
```bash
python evaluate_model.py
python benchmark.py
python gemini_benchmark.py
python compare_benchmark.py
```

---

## Benchmark Results

Local 4-bit Unsloth Llama-3-8B LoRA inference vs. Cloud Gemini API latency across add/delete food commands:

![Edge GPU vs Cloud API Latency Comparison](latency_comparison.png)
