import pandas as pd
import os
import numpy as np
import matplotlib.pyplot as plt

"""This script generates topic-level analysis figures for the BLEnD experiments.
It visualizes model performance across topics, languages, and training stages,
including local vs. English evaluation, stage-wise comparisons, and global topic
robustness summaries used in the analysis section of the paper."""


# Global plotting style used for all topic-level figures
plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
})


# Resolve paths relative to this script
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "..", "analysis_outputs")
PLOT_DIR = os.path.join(OUT_DIR, "plots")
os.makedirs(PLOT_DIR, exist_ok=True)

DATA_PATH = os.path.join(
    OUT_DIR,
    "accuracy_by_topic_country_language_stage.csv"
)


# Load aggregated topic-level accuracy results
df = pd.read_csv(DATA_PATH)

TOPIC_ORDER = [
    "Food",
    "Sport",
    "Family",
    "Education",
    "Holidays/Celebration/Leisure",
    "Work life",
]

STAGE_ORDER = ["BASE", "ST1", "ST2"]


# Consistent color mapping for topics across all plots
COLORS = {
    "Food": "#440154",
    "Sport": "#46327e",
    "Family": "#365c8d",
    "Education": "#277f8e",
    "Holidays/Celebration/Leisure": "#1fa187",
    "Work life": "#73d055",
}


def add_value_labels(ax, fmt="{:.2f}", fontsize=8, y_offset=0.015):
    """Attach numeric value labels above bars."""
    for bar in ax.patches:
        height = bar.get_height()
        if np.isnan(height):
            continue
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height + y_offset,
            fmt.format(height),
            ha="center",
            va="bottom",
            fontsize=fontsize,
        )


# View 1: local-language vs English evaluation per country and stage
for country in ["Azerbaijan", "Assam", "Ethiopia"]:
    for stage in STAGE_ORDER:

        sub = df[(df.country == country) & (df.stage == stage)]

        if sub["language"].nunique() < 2:
            continue

        pivot = (
            sub.pivot(index="Topic", columns="language", values="accuracy")
            .reindex(TOPIC_ORDER)
        )

        ax = pivot.plot(
            kind="bar",
            figsize=(7, 4),
            ylim=(0, 1),
            width=0.8,
            color=[COLORS[t] for t in pivot.index],
        )

        add_value_labels(ax)

        ax.set_title(f"{country} – {stage}")
        ax.set_ylabel("Scores")
        ax.margins(x=0.05)
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout(pad=0.6)

        out = os.path.join(PLOT_DIR, f"{country}_{stage}_local_vs_english.png")
        plt.savefig(out, dpi=300)
        plt.close()

        print("Saved:", out)


# View 2: stage-wise comparison per country and language
for country in df["country"].unique():
    for language in df[df.country == country]["language"].unique():

        sub = df[(df.country == country) & (df.language == language)]

        pivot = (
            sub.pivot(index="Topic", columns="stage", values="accuracy")
            .reindex(TOPIC_ORDER)
        )

        pivot = pivot[[c for c in STAGE_ORDER if c in pivot.columns]]
        if pivot.shape[1] < 2:
            continue

        ax = pivot.plot(
            kind="bar",
            figsize=(7, 4),
            ylim=(0, 1),
            width=0.8,
            color=[COLORS[t] for t in pivot.index],
        )

        add_value_labels(ax)

        ax.set_title(f"{country} – {language}")
        ax.set_ylabel("Scores")
        ax.margins(x=0.05)
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout(pad=0.6)

        out = os.path.join(PLOT_DIR, f"{country}_{language}_stage_comparison.png")
        plt.savefig(out, dpi=300)
        plt.close()

        print("Saved:", out)


# View 3: global topic robustness across all settings
topic_summary = (
    df.groupby("Topic")
    .agg(
        mean_accuracy=("accuracy", "mean"),
        std_accuracy=("accuracy", "std"),
    )
    .reindex(TOPIC_ORDER)
)

fig, ax = plt.subplots(figsize=(7, 4), constrained_layout=True)

ax.bar(
    topic_summary.index,
    topic_summary["mean_accuracy"],
    yerr=topic_summary["std_accuracy"],
    capsize=3,
    width=0.6,
    color=[COLORS[t] for t in topic_summary.index],
)

add_value_labels(ax)

ax.set_ylim(0, 1)
ax.set_ylabel("Scores")
ax.set_title("Topic robustness")
plt.xticks(rotation=45, ha="right")

out = os.path.join(PLOT_DIR, "Topic_Robustness_Overview.png")
plt.savefig(out, dpi=300)
plt.close()

print("Saved:", out)


# View 4: topic comparison across local languages (ST2 only)
LOCAL_LANGS = {
    "UK": "English",
    "Azerbaijan": "Azerbaijani",
    "Assam": "Assamese",
    "Ethiopia": "Amharic",
}

local_df = df[
    (df["stage"] == "ST2")
    & df.apply(lambda r: LOCAL_LANGS.get(r["country"]) == r["language"], axis=1)
]

local_summary = (
    local_df.groupby(["country", "Topic"])
    .agg(mean_accuracy=("accuracy", "mean"))
    .reset_index()
)

countries = list(LOCAL_LANGS.keys())
topics = [t for t in TOPIC_ORDER if t in local_summary["Topic"].unique()]

x = np.arange(len(countries))
width = 0.13

fig, ax = plt.subplots(figsize=(14, 5))

for i, topic in enumerate(topics):
    values = [
        local_summary[
            (local_summary["country"] == country)
            & (local_summary["Topic"] == topic)
        ]["mean_accuracy"].values[0]
        if not local_summary[
            (local_summary["country"] == country)
            & (local_summary["Topic"] == topic)
        ].empty
        else 0
        for country in countries
    ]

    bars = ax.bar(
        x + i * width,
        values,
        width,
        label=topic,
        color=COLORS[topic],
    )

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

ax.set_xticks(x + width * (len(topics) / 2))
ax.set_xticklabels(countries)
ax.set_ylabel("Scores (local language)")
ax.set_ylim(0, 1)
ax.set_title("Topic scores across local languages")
ax.legend()
plt.tight_layout()

out = os.path.join(PLOT_DIR, "Local_Languages_Topic_Comparison.png")
plt.savefig(out, dpi=300, bbox_inches="tight")
plt.close()

print("Saved:", out)


# View 5: topic comparison using English translations (ST2 only)
TRANS_LANGS = {
    "Azerbaijan": "English",
    "Assam": "English",
    "Ethiopia": "English",
}

trans_df = df[
    (df["stage"] == "ST2")
    & df.apply(lambda r: TRANS_LANGS.get(r["country"]) == r["language"], axis=1)
]

trans_summary = (
    trans_df.groupby(["country", "Topic"])
    .agg(mean_accuracy=("accuracy", "mean"))
    .reset_index()
)

countries = list(TRANS_LANGS.keys())
topics = [t for t in TOPIC_ORDER if t in trans_summary["Topic"].unique()]

x = np.arange(len(countries))
width = 0.13

fig, ax = plt.subplots(figsize=(14, 5))

for i, topic in enumerate(topics):
    values = [
        trans_summary[
            (trans_summary["country"] == country)
            & (trans_summary["Topic"] == topic)
        ]["mean_accuracy"].values[0]
        if not trans_summary[
            (trans_summary["country"] == country)
            & (trans_summary["Topic"] == topic)
        ].empty
        else 0
        for country in countries
    ]

    bars = ax.bar(
        x + i * width,
        values,
        width,
        label=topic,
        color=COLORS[topic],
    )

    for bar in bars:
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f"{height:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

ax.set_xticks(x + width * (len(topics) / 2))
ax.set_xticklabels(countries)
ax.set_ylabel("Scores (translations)")
ax.set_ylim(0, 1)
ax.set_title("Topic scores across translations")
ax.legend()
plt.tight_layout()

out = os.path.join(PLOT_DIR, "Translation_Topic_Comparison.png")
plt.savefig(out, dpi=300, bbox_inches="tight")
plt.close()

print("Saved:", out)

