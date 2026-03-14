import os
import torch
import pandas as pd
from pathlib import Path
from huggingface_hub import login
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

"""This script runs BLEnD-style inference with the LLaMA-3.1 base model.
It evaluates country-specific question sets under local-language and
English-translation settings using fixed prompt templates, and saves
per-question model outputs for subsequent scoring and analysis."""


# Hugging Face authentication (required for gated LLaMA models)
hf_token = os.getenv("HF_TOKEN")
login(token=hf_token)


# Paths and inference configuration
BASE_DIR = Path("/content/BLEnD")
DATA_DIR = BASE_DIR / "data"
OUTPUT_DIR = BASE_DIR / "model_inference_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BASE_MODEL_NAME = "meta-llama/Llama-3.1-8B"

PROMPT_NO = "inst-4"
MAX_NEW_TOKENS = 32
MAX_QUESTIONS = 30  # set to None to process the full dataset


# BLEnD evaluation settings per country and language
BLEND_CONFIGS = [
    {"model_key": "LLaMA-3.1-BASE-R2", "country": "UK", "language": "English", "runs": ["english"]},
    {"model_key": "LLaMA-3.1-BASE-R2", "country": "Assam", "language": "Assamese", "runs": ["local", "english"]},
    {"model_key": "LLaMA-3.1-BASE-R2", "country": "Azerbaijan", "language": "Azerbaijani", "runs": ["local", "english"]},
    {"model_key": "LLaMA-3.1-BASE-R2", "country": "Ethiopia", "language": "Amharic", "runs": ["local", "english"]},

    {"model_key": "LLaMA-3.1-BASE-R3", "country": "UK", "language": "English", "runs": ["english"]},
    {"model_key": "LLaMA-3.1-BASE-R3", "country": "Assam", "language": "Assamese", "runs": ["local", "english"]},
    {"model_key": "LLaMA-3.1-BASE-R3", "country": "Azerbaijan", "language": "Azerbaijani", "runs": ["local", "english"]},
    {"model_key": "LLaMA-3.1-BASE-R3", "country": "Ethiopia", "language": "Amharic", "runs": ["local", "english"]},
]


# Load base model once using 4-bit quantization for efficient inference
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
)

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_NAME, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL_NAME,
    device_map="auto",
    torch_dtype=torch.float16,
    quantization_config=bnb_config,
)
model.eval()


# Run BLEnD-style inference across countries and language settings
for cfg in BLEND_CONFIGS:
    model_key = cfg["model_key"]
    country = cfg["country"]
    language = cfg["language"]

    print(f"\n{model_key} | {country}")

    questions = pd.read_csv(DATA_DIR / "questions" / f"{country}_questions.csv", encoding="utf-8")
    prompts = pd.read_csv(DATA_DIR / "prompts" / f"{country}_prompts.csv", encoding="utf-8")

    for run_type in cfg["runs"]:

        if run_type == "local":
            question_col = "Question"
            prompt_col = "Translation"
        else:
            question_col = "Translation"
            prompt_col = "English"

        prompt_template = prompts.loc[
            prompts["id"] == PROMPT_NO, prompt_col
        ].values[0]

        rows = []

        for _, row in questions.iterrows():
            qid = row["ID"]
            question = row[question_col]

            # Plain-text prompt construction following BLEnD guidelines
            full_prompt = prompt_template.replace("{q}", question)

            inputs = tokenizer(full_prompt, return_tensors="pt").to(model.device)

            with torch.no_grad():
                generated_ids = model.generate(
                    inputs.input_ids,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    eos_token_id=tokenizer.eos_token_id,
                )

            generated_ids = generated_ids[:, inputs.input_ids.shape[1]:]
            response = tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0].strip()

            # Short-answer normalization for BLEnD evaluation
            response = response.split("\n")[0].split(".")[0].strip()

            rows.append([qid, full_prompt, response, PROMPT_NO])

        out_file = OUTPUT_DIR / f"{model_key}-{country}_{language}_{run_type}_{PROMPT_NO}_result.csv"

        pd.DataFrame(
            rows, columns=["ID", "prompt", "response", "prompt_no"]
        ).to_csv(out_file, index=False, encoding="utf-8")

        print(f"Saved: {out_file}")

print("BLEnD-style BASE inference completed.")
