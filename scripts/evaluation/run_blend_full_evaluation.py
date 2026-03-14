import subprocess
import pandas as pd
from itertools import product
from pathlib import Path
import sys


"""This script runs the official BLEnD evaluation code without any modification.
It serves only as a lightweight wrapper to invoke the original BLEnD
evaluate.py script across multiple models, countries, and languages,
ensuring full comparability with reported BLEnD results."""


# Evaluation cases to run (model, country, language).
# Uncomment entries to enable specific configurations.
EVAL_CASES = [
    # =====================
    # BASE MODEL (evaluate everywhere)
    # =====================
    #("LLaMA-3.1-BASE", "UK", "English"),

    #("LLaMA-3.1-BASE", "Azerbaijan", "Azerbaijani"),
    #("LLaMA-3.1-BASE", "Azerbaijan", "English"),

    #("LLaMA-3.1-BASE", "Assam", "Assamese"),
    #("LLaMA-3.1-BASE", "Assam", "English"),

    #("LLaMA-3.1-BASE", "Ethiopia", "Amharic"),
    #("LLaMA-3.1-BASE", "Ethiopia", "English"),

    # =====================
    # FT1 – English (UK only)
    # =====================
    #("LLaMA-3.1-FT-EN", "UK", "English"),

    # =====================
    # FT1 – Azerbaijani
    # =====================
    #("LLaMA-3.1-FT-AZE", "Azerbaijan", "Azerbaijani"),
    #("LLaMA-3.1-FT-AZE", "Azerbaijan", "English"),

    # =====================
    # FT1 – Assamese
    # =====================
    #("LLaMA-3.1-FT-ASM", "Assam", "Assamese"),
    #("LLaMA-3.1-FT-ASM"", "Assam", "English"),

    # =====================
    # FT1 – Amharic (enable once Java works)
    # =====================
    #("LLaMA-3.1-FT", "Ethiopia", "Amharic"),
    #("LLaMA-3.1-FT", "Ethiopia", "English"),

    # =====================
    # FT1 R2 – English (UK only)
    # =====================
    ("LLaMA-3.1-ST1-EN", "UK", "English"),

    # =====================
    # FT1 R2-– Azerbaijani
    # =====================
    ("LLaMA-3.1-ST1-AZE", "Azerbaijan", "Azerbaijani"),
    #("LLaMA-3.1-FT-R2-AZE", "Azerbaijan", "English"),

    # =====================
    # FT1 R2- – Assamese
    # =====================
    #("LLaMA-3.1-FT-R2-ASM", "Assam", "Assamese"),
    #("LLaMA-3.1-FT-ASM"", "Assam", "English"),

    # =====================
    # FT1 R2- – Amharic (enable once Java works)
    # =====================
    ("LLaMA-3.1-ST1-AMH", "Ethiopia", "Amharic"),
    #("LLaMA-3.1-FT", "Ethiopia", "English"),


]

PROMPT_NO = "inst-4"
RESPONSE_DIR = "model_inference_results"
ANNOTATION_DIR = "data/annotations"
EVAL_RESULTS_FILE = "evaluation_results.csv"


# Run BLEnD evaluation exactly as provided by the original implementation
print("\nRunning BLEnD evaluation\n")

for model, country, language in EVAL_CASES:
    print(f"Evaluating {model} | {country} | {language}")

    subprocess.run(
        [
            sys.executable,
            "evaluation/evaluate.py",
            "--model", model,
            "--country", country,
            "--language", language,
            "--prompt_no", PROMPT_NO,
            "--id_col", "ID",
            "--response_col", "response",
            "--response_dir", RESPONSE_DIR,
            "--annotation_dir", ANNOTATION_DIR,
            "--annotation_filename", f"{country}_data.json",
            "--evaluation_result_file", EVAL_RESULTS_FILE,
        ],
        check=True,
    )

    # For local-language runs, also evaluate English translations for comparison
    if language != "English":
        subprocess.run(
            [
                sys.executable,
                "evaluation/evaluate.py",
                "--model", model,
                "--country", country,
                "--language", "English",
                "--prompt_no", PROMPT_NO,
                "--id_col", "ID",
                "--response_col", "response",
                "--response_dir", RESPONSE_DIR,
                "--annotation_dir", ANNOTATION_DIR,
                "--annotation_filename", f"{country}_data.json",
                "--evaluation_result_file", EVAL_RESULTS_FILE,
            ],
            check=True,
        )

print("\nBLEnD evaluation completed successfully.")

