import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re
import os
from matplotlib import font_manager

"""This script analyses the vocabulary composition of the filtered WebFAQ
cultural subsets used as Stage 1 training data.  It computes per-language
vocabulary sizes (after stopword removal), generates comparative bar charts
and top-word frequency plots, and prints the full top-100 word list for
manual stopword curation."""

# Configuration
files = {
    "Azerbaijani": "/home/abdulla/Desktop/NLP_Project/web_faq_processed/filtered_webfaq/webfaq_aze_cultural_subset_seed_NONE.jsonl",
    "English": "/home/abdulla/Desktop/NLP_Project/web_faq_processed/filtered_webfaq/webfaq_eng_cultural_subset_seed_NONE.jsonl",
    "Amharic": "/home/abdulla/Desktop/NLP_Project/web_faq_processed/filtered_webfaq/webfaq_amh_cultural_subset_seed_NONE.jsonl"
}

# Font Configuration
AMHARIC_FONT_PATH = "/usr/share/fonts/truetype/noto/NotoSansEthiopic-Regular.ttf" 

try:
    amharic_prop = font_manager.FontProperties(fname=AMHARIC_FONT_PATH)
    print(f"Loaded Amharic font: {amharic_prop.get_name()}")
except:
    print(f"WARNING: Could not load font at {AMHARIC_FONT_PATH}. Amharic text may not display.")
    amharic_prop = None 

STOPWORDS = {
    "English": set(['the', 'is', 'to', 'in', 'of', 'and', 'a', 'for', 'it', 'on', 'with', 'you', 'my', 'are', 'what', 'how', 'do', 'does', 'did', 'can', 'be', 'or', 'from', 'hdb', 'this', 'at', 'get', 'where', 'when', 'many', 'much', 'should', 'out']),
    
    "Azerbaijani": set([
        'bir',    # one / a
        'və',     # and
        'bu',     # this
        'da',     # also / too
        'ilə',    # with
        'üçün',   # for
        'ki',     # that (conjunction)
        'ən',     # most (superlative)
        'olan',   # which is / being
        'var',    # there is / has
        'yox',    # no / there is not
        'nə',     # what
        'necə',   # how
        'hansı',  # which
        'edir',   # does / makes
        'arası',  # between / among
        'qədər',  # until / as much as
        'uçur'    # flies (likely from "flight" queries)
    ]),

    "Amharic": set([
        'እንዴት',      # how
        'እችላለሁ',     # I can / can I
        'ነው',        # is
        'ምን',        # what
        'ላይ',        # on
        'እና',        # and
        'መመልከት',    # to watch / to view
        'ያህል',       # about / amount
        'መጠቀም',     # to use
        'ማውረድ',     # to download
        'ወደ',        # to / towards
        'ናይ',        # of (Note: Tigrinya/Dialect often found in web data)
        'በመጠቀም',    # by using
        'እንታይ',     # what (Note: Tigrinya word, likely dataset noise)
        'ምንድን',     # what
        'መክፈት',     # to open
        'የትኛው,ን',   # which one (accusative) [Note: contains comma artifact]
        'ለመክፈ,ት',   # to open [Note: contains comma artifact]
        'ይፈጃል',      # it takes (time/cost)
        'ለመመልከት',   # to watch / to view
        'ይኖርብኛል',    # I have to / I must
        'ነውን',       # is it?
        'ምንድነው',    # what is it
        'ውስጥ',       # inside / in
        'የትኛውን',     # which one (accusative)
        'ለመክፈት'     # to open
    ])
}

def get_tokens(text, lang):
    text = text.lower()
    tokens = re.findall(r'\w+', text)
    stops = STOPWORDS.get(lang, set())
    return [t for t in tokens if t not in stops and not t.isdigit() and len(t) > 1]

# ANALYSIS
stats = []
top_words_dict = {}

print("Running Analysis")

for lang, filepath in files.items():
    if not os.path.exists(filepath):
        print(f"Skipping {lang} (File not found)")
        continue
        
    try:
        df = pd.read_json(filepath, lines=True)
        all_text = " ".join(df['question'].astype(str).tolist())
        tokens = get_tokens(all_text, lang)
        
        vocab_size = len(set(tokens))
        stats.append({"Language": lang, "Vocab Size": vocab_size})
        
        if lang == "Amharic":
            print("TOP 100 AMHARIC WORDS (Copy specific words to STOPWORDS list)")
            top_100 = Counter(tokens).most_common(100)
            for word, count in top_100:
                print(f"'{word}',  # Count: {count}")

        common_words = Counter(tokens).most_common(10)
        top_words_dict[lang] = common_words
        
        print(f"{lang}: Vocab Size={vocab_size}")
        
    except Exception as e:
        print(f"Error processing {lang}: {e}")

# Vocab Size
if stats:
    df_stats = pd.DataFrame(stats)
    plt.figure(figsize=(8, 6))
    sns.barplot(data=df_stats, x='Language', y='Vocab Size', palette='viridis')
    plt.title('Vocabulary Size by Language', fontsize=14)
    plt.ylabel('Unique Words', fontsize=12)
    plt.savefig('webfaq_vocab_size_comparison.png')
    print("Saved vocab_size_comparison.png")

# Top Words
if top_words_dict:
    num_langs = len(top_words_dict)
    fig, axes = plt.subplots(1, num_langs, figsize=(6 * num_langs, 6))
    if num_langs == 1: axes = [axes]
    
    for ax, (lang, words) in zip(axes, top_words_dict.items()):
        labels, values = zip(*words)
        
        sns.barplot(x=list(values), y=list(labels), ax=ax, palette='viridis', hue=list(labels), legend=False)
        
        ax.set_title(f'Top Words: {lang}', fontsize=14)
        ax.set_xlabel('Frequency')
        
        # Apply specific font properties for Amharic
        if lang == "Amharic" and amharic_prop:
            ax.set_yticklabels(labels, fontproperties=amharic_prop, fontsize=12)
        else:
            ax.set_yticklabels(labels, fontsize=10)

    plt.tight_layout()
    plt.savefig('webfaq_top_words_distribution.png')
    print("Saved top_words_distribution.png")