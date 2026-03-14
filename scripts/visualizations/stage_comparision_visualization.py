import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

"""This script generates the main quantitative figures and tables used in the analysis,
including stage-wise model comparisons and local vs. English evaluation results
on the BLEnD benchmark."""

# Paths and evaluation setting
CSV_PATH = "analysis_outputs/evaluation_results/evaluation_results.csv"
METRIC = "SEM-B"


# Color scheme used consistently across figures
PALETTE_STAGE = {
    "BASE": "#46327e",
    "ST1": "#277f8e",
    "ST2": "#1fa187",
}

PALETTE_LANG = {
    "Local": "#277f8e",
    "English": "#1fa187",
}

sns.set_theme(
    style="whitegrid",
    font_scale=1.15,
    rc={
        "axes.edgecolor": "#222222",
        "grid.color": "#DDDDDD",
        "grid.linewidth": 0.8,
    },
)


def annotate_bars(ax, fmt="{:.1f}", threshold=5):
    """Annotate bar values, adapting placement for small bars."""
    for p in ax.patches:
        height = p.get_height()
        if pd.isna(height) or height <= 0:
            continue

        x = p.get_x() + p.get_width() / 2
        inside = height >= threshold

        ax.annotate(
            fmt.format(height),
            (x, height),
            ha="center",
            va="top" if inside else "bottom",
            fontsize=9,
            color="white" if inside else "black",
            xytext=(0, -4 if inside else 3),
            textcoords="offset points",
        )


# Load and filter evaluation results
df = pd.read_csv(CSV_PATH)
df = df[df["eval_method"] == METRIC].copy()
df["score"] = pd.to_numeric(df["score"], errors="coerce")
df = df.drop_duplicates()


def extract_stage(model_name):
    if "ST1" in model_name:
        return "ST1"
    if "BASE" in model_name:
        return "BASE"
    return "ST2"


df["stage"] = df["model"].apply(extract_stage)

# Local-language vs English evaluation split
df["lang_type"] = "Local"
df.loc[df["language"] == "English", "lang_type"] = "English"

stage_order = ["BASE", "ST1", "ST2"]
country_order = ["UK", "Azerbaijan", "Assam", "Ethiopia"]


# Figure 1: model progression under English evaluation (excluding UK)
fig1_df = df[(df["lang_type"] == "English") & (df["country"] != "UK")]

plt.figure(figsize=(7.2, 4.2))
ax = sns.barplot(
    data=fig1_df,
    x="country",
    y="score",
    hue="stage",
    order=["Azerbaijan", "Assam", "Ethiopia"],
    hue_order=stage_order,
    palette=PALETTE_STAGE,
)
plt.title("Model Progression (English Evaluation)")
plt.ylabel("SEM-B Score")
plt.xlabel("")
plt.legend(title="")
annotate_bars(ax)
plt.tight_layout()
plt.savefig("fig1_model_progression_english.png", dpi=300)
plt.close()


# Figure 2: local vs English evaluation for BASE model (excluding UK)
fig2_df = df[(df["stage"] == "BASE") & (df["country"] != "UK")]

plt.figure(figsize=(7.6, 4.4))
ax = sns.barplot(
    data=fig2_df,
    x="country",
    y="score",
    hue="lang_type",
    order=["Azerbaijan", "Assam", "Ethiopia"],
    hue_order=["Local", "English"],
    palette=PALETTE_LANG,
)
plt.title("Local vs English Evaluation (BASE)")
plt.ylabel("SEM-B Score")
plt.xlabel("")
plt.legend(title="")
annotate_bars(ax)
plt.tight_layout()
plt.savefig("fig2_local_vs_english_base.png", dpi=300)
plt.close()


# Figure 3: ST1 vs ST2 comparison (local and English combined, excluding UK)
fig3_df = df[(df["stage"].isin(["ST1", "ST2"])) & (df["country"] != "UK")]

plt.figure(figsize=(7.6, 4.4))
ax = sns.barplot(
    data=fig3_df,
    x="country",
    y="score",
    hue="stage",
    order=["Azerbaijan", "Assam", "Ethiopia"],
    hue_order=["ST1", "ST2"],
    palette=PALETTE_STAGE,
)
plt.title("ST1 vs ST2 (Local + English Combined)")
plt.ylabel("SEM-B Score")
plt.xlabel("")
plt.legend(title="")
annotate_bars(ax)
plt.tight_layout()
plt.savefig("fig3_st1_vs_ft.png", dpi=300)
plt.close()


# Figure 4: model progression under local-language evaluation
fig4_df = df[
    (df["lang_type"] == "Local")
    | ((df["country"] == "UK") & (df["language"] == "English"))
]

plt.figure(figsize=(7.6, 4.4))
ax = sns.barplot(
    data=fig4_df,
    x="country",
    y="score",
    hue="stage",
    order=country_order,
    hue_order=stage_order,
    palette=PALETTE_STAGE,
)
plt.title("Model Progression (Local Language Evaluation)")
plt.ylabel("SEM-B Score")
plt.xlabel("")
plt.legend(title="")
annotate_bars(ax)
plt.tight_layout()
plt.savefig("fig4_stage_progression_local.png", dpi=300)
plt.close()


# Stage-wise score differences for table reporting
stage_gain = fig4_df.pivot_table(
    index="country",
    columns="stage",
    values="score",
    aggfunc="mean",
)

stage_gain["ST1_minus_BASE"] = stage_gain["ST1"] - stage_gain["BASE"]
stage_gain["ST2_minus_ST1"] = stage_gain["ST2"] - stage_gain["ST1"]
stage_gain["ST2_minus_BASE"] = stage_gain["ST2"] - stage_gain["BASE"]

stage_gain.to_csv("table_stage_gains.csv")

print("Stage comparison figures generated")
print("table_stage_gains.csv saved")
