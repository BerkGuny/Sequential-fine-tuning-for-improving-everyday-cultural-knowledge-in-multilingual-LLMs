import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

"""This script generates distribution-level summaries for the filtered WebFAQ
cultural subsets.  It produces sample-count bar charts, question-length
kernel-density plots, and per-language descriptive statistics (mean, standard
deviation, vocabulary size) used to characterise the Stage 1 training data
in the dataset section of the report."""

# File paths
files = {
    "Azerbaijani": "/home/abdulla/Desktop/NLP_Project/web_faq_processed/filtered_webfaq/webfaq_aze_cultural_subset_seed_NONE.jsonl",
    "English": "/home/abdulla/Desktop/NLP_Project/web_faq_processed/filtered_webfaq/webfaq_eng_cultural_subset_seed_NONE.jsonl",
    "Amharic": "/home/abdulla/Desktop/NLP_Project/web_faq_processed/filtered_webfaq/webfaq_amh_cultural_subset_seed_NONE.jsonl"
}

data = []

print("WebFAQ-Culture Analysis")
for lang, filepath in files.items():
    try:
        df = pd.read_json(filepath, lines=True)
        
        # Calculate Word Count (Simple split)
        df['word_count'] = df['question'].astype(str).apply(lambda x: len(x.split()))
        
        # Calculate Vocab Size (Unique words)
        all_text = " ".join(df['question'].astype(str).tolist()).lower()
        vocab_size = len(set(all_text.split()))
        
        # Store Stats
        mean_len = df['word_count'].mean()
        std_dev = df['word_count'].std()
        count = len(df)
        
        data.append({
            "Language": lang,
            "Count": count,
            "Avg_Length": mean_len,
            "Std_Dev": std_dev,
            "Vocab_Size": vocab_size,
            "lengths": df['word_count'] # Store for plotting
        })
        
        print(f"{lang}: Samples={count}, Mean={mean_len:.2f}, SD={std_dev:.2f}, Vocab={vocab_size}")
        
    except Exception as e:
        print(f"Error reading {lang}: {e}")

# Create Summary DataFrame
df_summary = pd.DataFrame(data).set_index("Language")

# -Language Distribution
plt.figure(figsize=(8, 5))
sns.barplot(x=df_summary.index, y=df_summary['Count'], palette="viridis")
plt.title("Sample Count Distribution (Training Subset)")
plt.ylabel("Number of Samples")
plt.savefig("webfaq_language_distribution.png")
print("Saved webfaq_language_distribution.png")

# Sentence Length Histograms
plt.figure(figsize=(10, 6))
for entry in data:
    sns.kdeplot(entry['lengths'], label=entry['Language'], fill=True, alpha=0.3)
plt.title("Question Length Distribution (Kernel Density)")
plt.xlabel("Number of Words")
plt.xlim(0, 30)
plt.legend()
plt.savefig("webfaq_length_distribution.png")
print("Saved webfaq_length_distribution.png")