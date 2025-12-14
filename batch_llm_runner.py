import os
import time
import pandas as pd
from tqdm import tqdm
from ollama import Client

# -----------------------------
# CONFIGURATION
# -----------------------------

# Get API key from environment variable
# Set it with: export OLLAMA_API_KEY="your-key-here" (Linux/Mac)
# Or: $env:OLLAMA_API_KEY="your-key-here" (Windows PowerShell)
API_KEY = os.getenv("OLLAMA_API_KEY", "")

if not API_KEY:
    raise ValueError("OLLAMA_API_KEY environment variable is not set. Please set it before running.")

client = Client(
    host="https://ollama.com",
    headers={'Authorization': 'Bearer ' + API_KEY}
)

# -----------------------------
# MODEL CALL FUNCTION
# -----------------------------

def call_ollama_cloud(prompt, model):
    try:
        response = client.chat(
            model,
            messages=[{"role": "user", "content": prompt}],
            stream=False   # no streaming, simpler for batch
        )
        return response["message"]["content"]
    except Exception as e:
        return f"OLLAMA_CLOUD_ERROR: {e}"

# -----------------------------
# MODELS
# -----------------------------

ALL_MODELS = {
    "gpt_oss_120b": lambda p: call_ollama_cloud(p, "gpt-oss:120b"),
    "deepseek": lambda p: call_ollama_cloud(p, "deepseek-v3.1:671b-cloud"),
    "qwen3": lambda p: call_ollama_cloud(p, "qwen3-coder:480b-cloud"),
    "gemma": lambda p: call_ollama_cloud(p, "gemma3:4b-cloud"),
}

# -----------------------------
# BATCH RUNNER
# -----------------------------

def run_batch(prompt_csv="prompts.csv", output_csv="results.csv"):

    # Script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    prompt_csv = os.path.join(script_dir, prompt_csv)
    output_csv = os.path.join(script_dir, output_csv)

    # Read CSV (UTF-8)
    df = pd.read_csv(prompt_csv)

    results = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        prompt = row["prompt"]

        for model_name, model_fn in ALL_MODELS.items():
            start = time.time()
            response = model_fn(prompt)
            latency = time.time() - start

            results.append({
                "prompt": prompt,
                "model": model_name,
                "response": response,
                "latency_sec": latency,
            })

    pd.DataFrame(results).to_csv(output_csv, index=False)
    print(f"\nSaved results to {output_csv}")


if __name__ == "__main__":
    run_batch()
