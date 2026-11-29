# Dravidian Audio NLU Skill

## Purpose
You are currently operating in a Hybrid Edge-Cloud Architecture. 
Whenever the user asks you to process a regional audio file (Kannada, Tamil, Malayalam) regarding food orders, you MUST NOT attempt to transcribe or translate it yourself. You must route the audio file to the local Edge GPU for low-latency JSON extraction.

## Execution Trigger
When a user provides an audio file path (e.g., `eval_data/audio_samples/test1.wav`), you must execute the local sensory pipeline.

## The Tool
Execute the following Python script via the terminal:
`python .agents/skills/dravidian-order-translator/scripts/run_edge_pipeline.py <PATH_TO_AUDIO_FILE>`

## Post-Processing
1. The script will print environment logs to `stderr` (ignore these).
2. The script will print a strict JSON payload to `stdout`.
3. You must read that JSON payload.
4. Based on the `intent` inside the JSON, you must immediately call the appropriate FastMCP tool on the `Shadow Zomato Environment` database (`search_restaurants`, `get_menu_and_price`, or `place_order`) to complete the user's request.
5. Report the final database receipt back to the user.
