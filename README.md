# Batch LLM runner

Collect answers to the same questions from several Ollama models. Each completed request is saved with its model ID, response, latency, attempt count, and success/error status. Interrupted runs can resume without repeating already checkpointed successful requests.

The standalone runner uses **Python's standard library only**. Python 3.12 or newer is recommended. For the complete comparison, RAG revision, optional evaluator, and a no-key demo, see [LLM_RAG](https://github.com/brianfeng31/LLM_RAG).

## Run

Set `OLLAMA_API_KEY` in your environment; `.env.example` shows the variables. The script does not automatically load `.env`. On Bash/Zsh, copy and edit the file, then use `set -a; source .env; set +a`. Do not commit the populated file.

```bash
# Check the provider's current API model IDs.
python3 batch_llm_runner.py --list-models

# Run three example prompts against three models.
python3 batch_llm_runner.py --prompts examples/prompts.csv --models-file examples/models.json --output runs/example/results.csv

# Resume the same run; retry only previously failed requests.
python3 batch_llm_runner.py --prompts examples/prompts.csv --models-file examples/models.json --output runs/example/results.csv --resume --retry-failed
```

The example makes nine initial generation requests. Cloud usage is governed by your Ollama account. The configured model IDs were advertised on 2026-09-22; update the JSON when the provider retires models. The preflight check catches unavailable IDs. These examples are not the original paper's model lineup. See [Ollama's cloud API instructions](https://docs.ollama.com/cloud).

For local Ollama, use `--host http://localhost:11434` with installed model IDs and no cloud key. All file paths are relative to the current working directory unless absolute.

## Inputs

`examples/prompts.csv` requires a `prompt` column. Empty prompts are rejected; duplicate question text is collected once per model. Model configuration is a JSON object mapping readable aliases to **distinct** API model IDs:

```json
{
  "gpt_oss_120b": "gpt-oss:120b",
  "gemma": "gemma4:31b",
  "qwen": "qwen3.5:397b"
}
```

The API key is read only when constructing a live client, not when importing the module. Importing the module performs no network calls. `run_batch(prompt_csv, output_csv)` remains available, with keyword options for models, client, resume, and retry behavior. `DEFAULT_MODELS` replaces the old dictionary of hard-coded model lambdas.

## Outputs and error handling

| Column | Meaning |
|---|---|
| `request_id` | Fingerprint for the prompt/model pair within this run |
| `prompt` | Original question |
| `model`, `model_id` | Human-readable alias and actual API ID |
| `response` | Answer text, empty on failure |
| `status` | `success` or `error` |
| `latency_sec`, `attempts` | Elapsed request time including retries and attempt count |
| `error` | Failure description, separate from answer text |
| `completed_at` | UTC timestamp |

The adjacent `.meta.json` file records input and generation settings plus a fingerprint, without credentials. Existing run files are not overwritten unless `--resume` is given. Resume refuses changed questions/model mappings/generation settings; choose a new output path instead. `--retry-failed` explicitly retries failed records.

Writes use a flushed temporary file and atomic replacement after each response. A crash between receiving a remote response and writing its checkpoint can still repeat that one request. Use one process per output file; this is not a multi-writer database.

Temporary connection failures, timeouts, HTTP 429, and selected server errors receive bounded retries. Permanent client errors such as HTTP 401 are not repeatedly retried. Empty or truncated model responses are recorded as errors. Use `--help` to configure timeout, retries, temperature, host, and token limit.

Exit codes: `0` all responses succeeded; `1` some requests failed but results were saved; `2` input/configuration error; `130` interrupted.

## Tests

```bash
python3 -m unittest discover -s tests -v
```

Tests need no API key, dependencies, or internet connection. They cover request formatting, retries, failure handling, interruption/resume, duplicates, and input/configuration mismatches. The HTTP client was also checked against Ollama's public model-list endpoint. An authenticated cloud generation run has not been verified in this environment because no API key was configured.

The runner and its tests are mirrored in the complete [RAG demo](https://github.com/brianfeng31/LLM_RAG), so a reviewer can run that project without installing this repository separately.
