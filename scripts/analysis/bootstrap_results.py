import pandas as pd
import numpy as np
from pathlib import Path

"""This script performs paired bootstrap resampling to assess statistical
significance between base and fine-tuned models on BLEnD evaluation scores.
It computes confidence intervals and p-values over per-example differences
and produces summary tables used in the analysis section."""

# Paths and evaluation settings
RESULTS_DIR = Path("model_inference_results/scores")
ID_COL = "ID"
SCORE_COL = "weight_score"

# Paired bootstrap parameters (Dror et al., 2018)
N_BOOTSTRAPS = 5000
CONF_LEVEL = 0.95
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


# Score files for base and fine-tuned models, indexed by (country, language)
BASE_FILES = {
    ("Assam", "Assamese"): "LLaMA-3.1-BASE_Assam_Assamese_inst-4_response_score.csv",
    ("Assam", "English"): "LLaMA-3.1-BASE_Assam_English_inst-4_response_score.csv",

    ("Azerbaijan", "Azerbaijani"): "LLaMA-3.1-BASE_Azerbaijan_Azerbaijani_inst-4_response_score.csv",
    ("Azerbaijan", "English"): "LLaMA-3.1-BASE_Azerbaijan_English_inst-4_response_score.csv",

    ("Ethiopia", "Amharic"): "LLaMA-3.1-BASE_Ethiopia_Amharic_inst-4_response_score.csv",
    ("Ethiopia", "English"): "LLaMA-3.1-BASE_Ethiopia_English_inst-4_response_score.csv",

    ("UK", "English"): "LLaMA-3.1-BASE_UK_English_inst-4_response_score.csv",
}

FT_FILES = {
    ("Assam", "Assamese"): "LLaMA-3.1-FT-ASM_Assam_Assamese_inst-4_response_score.csv",
    ("Assam", "English"): "LLaMA-3.1-FT-ASM_Assam_English_inst-4_response_score.csv",

    ("Azerbaijan", "Azerbaijani"): "LLaMA-3.1-FT-AZE_Azerbaijan_Azerbaijani_inst-4_response_score.csv",
    ("Azerbaijan", "English"): "LLaMA-3.1-FT-AZE_Azerbaijan_English_inst-4_response_score.csv",

    ("Ethiopia", "Amharic"): "LLaMA-3.1-FT_Ethiopia_Amharic_inst-4_response_score.csv",
    ("Ethiopia", "English"): "LLaMA-3.1-FT_Ethiopia_English_inst-4_response_score.csv",

    ("UK", "English"): "LLaMA-3.1-FT-EN_UK_English_inst-4_response_score.csv",
}

# Bootstrap function: All significance results are computed using paired bootstrap resampling over per-example evaluation scores 
# (5,000 samples, 95% confidence interval)
def paired_bootstrap(base_scores, ft_scores):
    """Paired bootstrap resampling over per-example evaluation scores."""
    n = len(base_scores)
    diffs = []

    for _ in range(N_BOOTSTRAPS):
        idx = np.random.choice(n, n, replace=True)
        diffs.append(ft_scores[idx].mean() - base_scores[idx].mean())

    diffs = np.array(diffs)

    alpha = 1 - CONF_LEVEL
    ci_low = np.percentile(diffs, 100 * (alpha / 2))
    ci_high = np.percentile(diffs, 100 * (1 - alpha / 2))
    p_value = np.mean(diffs <= 0)

    return ci_low, ci_high, p_value

# Read out score files and run bootstrap function across each
results = []

for key in BASE_FILES:
    country, language = key

    base_path = RESULTS_DIR / BASE_FILES[key]
    ft_path = RESULTS_DIR / FT_FILES[key]

    assert base_path.exists()
    assert ft_path.exists()

    base_df = pd.read_csv(base_path)[[ID_COL, SCORE_COL]].rename(
        columns={SCORE_COL: "base_score"}
    ).dropna()

    ft_df = pd.read_csv(ft_path)[[ID_COL, SCORE_COL]].rename(
        columns={SCORE_COL: "ft_score"}
    ).dropna()

    # Align examples to ensure paired comparison
    df = pd.merge(base_df, ft_df, on=ID_COL, how="inner")

    base_scores = df["base_score"].values
    ft_scores = df["ft_score"].values

    observed_diff = ft_scores.mean() - base_scores.mean()
    ci_low, ci_high, p_value = paired_bootstrap(base_scores, ft_scores)

    results.append({
        "country": country,
        "language": language,
        "n_samples": len(df),
        "base_mean": base_scores.mean(),
        "ft_mean": ft_scores.mean(),
        "observed_diff": observed_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "p_value": p_value,
        "significant": ci_low > 0
    })

# Generate final results table to display significance results and further details.
results_df = pd.DataFrame(results)

for col in ["base_mean", "ft_mean", "observed_diff", "ci_low", "ci_high", "p_value"]:
    results_df[col] = results_df[col].round(6)

results_df.to_csv("bootstrap_results_explicit.csv", index=False)
