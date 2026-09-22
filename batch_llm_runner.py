import os
import time
import pandas as pd
from tqdm import tqdm
from ollama import Client


client = None


def call_ollama_cloud(prompt, model):
    global client
    if client is None:
        api_key = os.getenv("OLLAMA_API_KEY", "")
        if not api_key:
            raise ValueError("Set OLLAMA_API_KEY before making cloud requests.")
        client = Client(
            host="https://ollama.com",
            headers={"Authorization": "Bearer " + api_key},
            timeout=60.0,
        )
    try:
        response = client.chat(
            model,
            messages=[{"role": "user", "content": prompt}],
            stream=False
        )
        answer = response["message"]["content"].strip()
        if not answer or response.get("done_reason") == "length":
            raise ValueError("Model returned an empty or truncated answer.")
        return answer
    except Exception as e:
        return f"OLLAMA_CLOUD_ERROR: {e}"


ALL_MODELS = {
    "gpt_oss_120b": lambda p: call_ollama_cloud(p, "gpt-oss:120b"),
    "deepseek": lambda p: call_ollama_cloud(p, "deepseek-v4.1-flash"),
    "qwen3": lambda p: call_ollama_cloud(p, "qwen3.5:397b"),
    "gemma": lambda p: call_ollama_cloud(p, "gemma4:31b"),
}


def run_batch(prompt_csv="prompts.csv", output_csv="results.csv"):


    script_dir = os.path.dirname(os.path.abspath(__file__))
    prompt_csv = os.path.join(script_dir, prompt_csv)
    output_csv = os.path.join(script_dir, output_csv)


    df = pd.read_csv(prompt_csv, dtype=str, keep_default_na=False)
    if "prompt" not in df.columns or df.empty:
        raise ValueError("Input CSV must contain a prompt column and at least one row.")
    if not df["prompt"].str.strip().ne("").all():
        raise ValueError("Prompts must not be blank.")
    if df["prompt"].duplicated().any():
        raise ValueError("Use one row per unique prompt so RAG can identify each answer.")

    results = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        prompt = row["prompt"]

        for model_name, model_fn in ALL_MODELS.items():
            start = time.perf_counter()
            response = model_fn(prompt)
            latency = time.perf_counter() - start

            results.append({
                "prompt": prompt,
                "model": model_name,
                "response": response,
                "latency_sec": latency,
            })

            pd.DataFrame(results).to_csv(output_csv + ".tmp", index=False)
            os.replace(output_csv + ".tmp", output_csv)

    print(f"\nSaved results to {output_csv}")
    if any(row["response"].startswith("OLLAMA_CLOUD_ERROR:") for row in results):
        raise RuntimeError("Some requests failed. See OLLAMA_CLOUD_ERROR entries in the CSV.")


if __name__ == "__main__":
    run_batch()
