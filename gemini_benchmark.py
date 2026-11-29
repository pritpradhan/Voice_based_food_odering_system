import time
import os
from google import genai

# 1. Configure the API Key
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    raise RuntimeError("Missing GEMINI_API_KEY environment variable. Set it before running this script.")
client = genai.Client(api_key=api_key)

print("🚀 Loading Gemini API Benchmark Environment...")

print("✅ Environment Ready. Running Benchmarks...\n")

test_string = "2 Chicken Biryani Order"
formatted_prompt = f"Instruction: Convert the following food command to strict JSON. Input: {test_string} Output: "

# Warmup run (To initialize the network connection and TLS handshake)
_ = client.models.generate_content(
    model='gemini-2.5-flash',
    contents=formatted_prompt
)

print("-" * 40)
print("📊 BENCHMARK 2: NLU Intent Extraction (Brain - Gemini 2.5 Flash)")

start_time = time.time()
# 2. Main Call
response = client.models.generate_content(
    model='gemini-2.5-flash',
    contents=formatted_prompt
)
end_time = time.time()

# 3. Output Processing
res = response.text.strip()
brain_latency = (end_time - start_time) * 1000

print(f"Input: '{test_string}'")
print(f"Raw Output:\n{res}")
print(f"⏱️ Latency: {brain_latency:.2f} ms")
print("-" * 40)
