# Batch LLM Runner

A Python research script for sending CSV prompts to multiple models through the Ollama Cloud API. It runs requests sequentially, tracks response times, displays progress, and saves results with Pandas.

## Setup

Use Python 3.12 or later. From this repository:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export OLLAMA_API_KEY="your-api-key"
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1` and set the key with `$env:OLLAMA_API_KEY="your-api-key"`. See [Ollama's cloud setup](https://docs.ollama.com/cloud) for obtaining a key.

## Usage

Create `prompts.csv` next to the script, with one unique, nonempty prompt per row:

```csv
prompt
"What is the capital of France?"
"Explain photosynthesis in two sentences."
```

You can also copy `examples/prompts.csv` to `prompts.csv`. Then run:

```bash
python batch_llm_runner.py
```

Or call the function directly:

```python
from batch_llm_runner import run_batch

run_batch(prompt_csv="examples/prompts.csv", output_csv="results.csv")
```

CSV paths are relative to the script; absolute paths also work. Output columns are `prompt`, `model`, `response`, and `latency_sec`.

Completed responses are saved after each request, so an interruption retains earlier answers. A new run starts over and replaces the output; there is no automatic resume or retry layer. Requests have a 60-second network timeout. Failed, empty, or truncated responses appear as `OLLAMA_CLOUD_ERROR:` entries, and the run reports failure after saving results. Review those entries before using the CSV.

Use the CSV with the companion [RAG script](https://github.com/brianfeng31/LLM_RAG) to give a selected model reference answers and collect a revised response.

## Models

Edit `ALL_MODELS` to change models. It maps CSV aliases to API IDs from the [public Ollama model list](https://ollama.com/api/tags), checked September 22, 2026:

| Alias | Current API model |
| --- | --- |
| `gpt_oss_120b` | `gpt-oss:120b` |
| `deepseek` | `deepseek-v4.1-flash` |
| `qwen3` | `qwen3.5:397b` |
| `gemma` | `gemma4:31b` |

These defaults are **not the exact historical experiment lineup**. Keep the RAG script's `MODEL_MAP` consistent when changing them. The CSV records aliases; keep each experiment's code/configuration alongside its results.

## Checks

```bash
python -m unittest discover -s tests -v
```

Tests use mocked cloud responses to check the SDK request, CSV output, interrupted runs, and failures without spending API credits. Importing the script does not require a key. Authenticated live cloud generation has not been verified.
