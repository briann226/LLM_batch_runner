# Batch LLM Runner

A Python script for running batch prompts against multiple LLM models via Ollama Cloud API.

## Features

- Run prompts from a CSV file against multiple models
- Track latency for each model response
- Export results to CSV
- Progress bar with tqdm

## Setup

1. Install dependencies:
```bash
pip install ollama pandas tqdm
```

2. Set your Ollama API key as an environment variable:

**Windows PowerShell:**
```powershell
$env:OLLAMA_API_KEY="your-api-key-here"
```

**Windows CMD:**
```cmd
set OLLAMA_API_KEY=your-api-key-here
```

**Linux/Mac:**
```bash
export OLLAMA_API_KEY="your-api-key-here"
```

## Usage

1. Create a `prompts.csv` file with a `prompt` column:
```csv
prompt
"What is Python?"
"Explain machine learning"
```

2. Run the script:
```bash
python batch_llm_runner.py
```

3. Results will be saved to `results.csv` with columns:
   - `prompt`: The input prompt
   - `model`: The model name used
   - `response`: The model's response
   - `latency_sec`: Response time in seconds

## Supported Models

- `gpt_oss_120b`: GPT-OSS 120B model
- `deepseek`: DeepSeek V3.1 671B Cloud
- `qwen3`: Qwen3 Coder 480B Cloud
- `gemma`: Gemma3 4B Cloud

## Configuration

You can modify the models in `ALL_MODELS` dictionary in the script to add or remove models.

