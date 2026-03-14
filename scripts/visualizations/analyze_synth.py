import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import ast
import re
from collections import Counter
from matplotlib import font_manager
import os
import numpy as np

"""This script produces exploratory visualizations for the synthetic cultural
QA datasets generated via Gemini.  It compares question-length distributions,
topic breakdowns, and top-word frequencies across all four target languages
(Amharic, Azerbaijani, Assamese, English), and optionally overlays the
corresponding WebFAQ structure data for cross-source comparison."""

# CONFIGURATION
FILES = {
    "Amharic": {
        "synth": "/home/abdulla/Desktop/NLP_Project/synth_data/blend_synth_amharic_20_topics_simple.csv",
        "webfaq": "/home/abdulla/Desktop/NLP_Project/web_faq_processed/filtered_webfaq/webfaq_amh_cultural_subset_seed_NONE.jsonl",
        "color": "green"
    },
    "Azerbaijani": {
        "synth": "/home/abdulla/Desktop/NLP_Project/synth_data/blend_synth_Azerbaijani_20_topics_simple.csv",
        "webfaq": "/home/abdulla/Desktop/NLP_Project/web_faq_processed/filtered_webfaq/webfaq_aze_cultural_subset_seed_NONE.jsonl",
        "color": "blue"
    },
    "Assamese": {
        "synth": "/home/abdulla/Desktop/NLP_Project/synth_data/blend_synth_Assamese_20_topics_simple.csv",
        "webfaq": None,
        "color": "red"
    },
    "English": {
        "synth": "/home/abdulla/Desktop/NLP_Project/synth_data/blend_synth_Eng_20_topics_simple.csv",
        "webfaq": "/home/abdulla/Desktop/NLP_Project/web_faq_processed/filtered_webfaq/webfaq_eng_cultural_subset_seed_NONE.jsonl",
        "color": "orange"
    }
}

# FONT CONFIGURATION
AMHARIC_FONT_PATH = "/usr/share/fonts/truetype/noto/NotoSansEthiopic-Regular.ttf"
ASSAMESE_FONT_PATH = "/usr/share/fonts/truetype/noto/NotoSansBengali-Regular.ttf" 

# Try Load Amharic
try:
    amharic_prop = font_manager.FontProperties(fname=AMHARIC_FONT_PATH)
    print(f"Loaded Amharic font: {amharic_prop.get_name()}")
except:
    print(f"WARNING: Could not load Amharic font at {AMHARIC_FONT_PATH}")
    amharic_prop = None 

# Try Load Assamese (Bengali Script)
try:
    if os.path.exists(ASSAMESE_FONT_PATH):
        assamese_prop = font_manager.FontProperties(fname=ASSAMESE_FONT_PATH)
        print(f"Loaded Assamese font: {assamese_prop.get_name()}")
    else:
        fallback = "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf"
        assamese_prop = font_manager.FontProperties(fname=fallback)
        print(f"Loaded Fallback font for Assamese: {assamese_prop.get_name()}")
except:
    print(f"WARNING: Could not load Assamese font.")
    assamese_prop = None 

# Topic Mapping
TOPIC_MAPPING = {
    "Traditional Meals": "Food", "Everyday Food & Snacks": "Food", "Tea Culture & Serving": "Food", 
    "Cooking Utensils & Methods": "Food", "Funeral Customs": "Rituals", "National Celebrations": "Rituals", 
    "Naming Traditions": "Rituals", "Hospitality & Guest Protocol": "Rituals", 
    "School Life & Curriculum": "Daily Life", "Local Transport & Commute": "Daily Life", 
    "Clothing & Dress Code": "Daily Life", "Local Games & Sports": "Daily Life", 
    "Traditional Music & Instruments": "Daily Life", "Work & Career Paths": "Daily Life", 
    "Higher Education Process": "Daily Life", "Family Structure & Hierarchy": "Daily Life", 
    "Housing & Home Layout": "Daily Life"
}

# DATA LOADING HELPER
def load_data(files_dict):
    data = {}
    for lang, paths in files_dict.items():
        lang_data = {"synth": None, "webfaq": None, "color": paths["color"]}
        
        # Load Synthetic (CSV)
        if paths["synth"] and os.path.exists(paths["synth"]):
            try:
                df = pd.read_csv(paths["synth"])
                processed = []
                for _, row in df.iterrows():
                    ans = str(row.get('Answers_Json', row.get('answer', '')))
                    if ans.strip().startswith("["):
                        try: ans = " ".join(ast.literal_eval(ans))
                        except: pass
                    
                    topic = row.get('Cultural_Topic', row.get('topic', 'Unknown'))
                    broad = TOPIC_MAPPING.get(topic, "Daily Life")
                    
                    processed.append({
                        "text": str(row.get('Question', row.get('question', ''))) + " " + ans,
                        "question": str(row.get('Question', row.get('question', ''))),
                        "topic": broad
                    })
                lang_data["synth"] = pd.DataFrame(processed)
                print(f"Loaded {lang} Synthetic: {len(lang_data['synth'])} rows")
            except Exception as e: print(f"Error loading {lang} Synth: {e}")

        # Load WebFAQ (JSONL)
        if paths["webfaq"] and os.path.exists(paths["webfaq"]):
            try:
                df = pd.read_json(paths["webfaq"], lines=True)
                lang_data["webfaq"] = df
                print(f"Loaded {lang} WebFAQ: {len(df)} rows")
            except Exception as e: print(f"Error loading {lang} WebFAQ: {e}")
            
        data[lang] = lang_data
    return data

DATA = load_data(FILES)

# GENERATE PLOT 1: Combined Question Length Distribution
plt.figure(figsize=(12, 8))
for lang, info in DATA.items():
    color = info["color"]
    if info["synth"] is not None:
        lens = info["synth"]['question'].apply(lambda x: len(re.findall(r'\w+', str(x))))
        sns.kdeplot(lens, label=f"{lang} (Synthetic)", color=color, linestyle="-", fill=True, alpha=0.1)
    if info["webfaq"] is not None:
        lens = info["webfaq"]['question'].apply(lambda x: len(re.findall(r'\w+', str(x))))
        sns.kdeplot(lens, label=f"{lang} (WebFAQ)", color=color, linestyle="--", linewidth=2)

plt.title("Question Length Distribution: Synthetic (Solid) vs WebFAQ (Dashed)", fontsize=16)
plt.xlabel("Number of Words", fontsize=12)
plt.ylabel("Density", fontsize=12)
plt.xlim(0, 30)
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig("combined_length_distribution.png")
print("Saved combined_length_distribution.png")

# GENERATE PLOT 2: Topic Distribution Grid
fig, axes = plt.subplots(1, 4, figsize=(28, 8))
axes = axes.flatten()

for i, lang in enumerate(["Amharic", "Azerbaijani", "Assamese", "English"]):
    ax = axes[i]
    if lang in DATA and DATA[lang]["synth"] is not None:
        df = DATA[lang]["synth"]
        counts = df['topic'].value_counts()
        colors = sns.color_palette('pastel')[0:len(counts)]
        ax.pie(counts, labels=counts.index, autopct='%1.1f%%', startangle=140, colors=colors, textprops={'fontsize': 24})
        ax.set_title(f"{lang} (Synthetic)", fontsize=26)
    else:
        ax.text(0.5, 0.5, "Data Not Available", ha='center')
        ax.axis('off')

plt.tight_layout()
plt.savefig("topic_distribution_grid.png")
print("Saved topic_distribution_grid.png")

# GENERATE PLOT 3: Top Words Grid
fig, axes = plt.subplots(2, 2, figsize=(16, 12))
axes = axes.flatten()

STOPWORDS = {
    "English": set([
        'the', 'is', 'in', 'and', 'to', 'of', 'a', 'or', 'for', 'it', 'on', 'with', 'as', 'are', 
        'what', 'also', 'often', 'many', 'typically', 'very', 'their', 'have', 'usually', 'like', 
        'they', 'especially', 'more', 'might', 'some', 'used', 'your', 'most', 'after', 'when', 
        'generally', 'from', 'there', 'this', 'can', 'be', 'do', 'does', 'did', 'at', 'about'
    ]),
    
    "Amharic": set([
        'እንዴት',   # How
        'ብዙውን',   # Mostly/Usually
        'ይችላል',   # It is possible/Can
        'አንዳንድ',   # Some
        'ምንድነው',  # What is it
        'ምንድን',   # What
        'አላቸው',   # They have
        'አይነት',   # Type/Kind
        'ዓይነት',   # Type/Kind (Variant)
        'ይችላሉ',   # They can
        'ይባላል',   # It is called
        'አብዛኛውን',  # The majority
        'በተለይ',   # Especially
        'በአብዛኛው', # Mostly
        'ምልክት',   # Sign/Symbol (Generic)
        'ይሰጣል',   # Is given
        'እንጠቀማለን', # We use
        'አስፈላጊ',   # Necessary
        'ያደርጋሉ',   # They do
        'ለምሳሌ',   # For example
        'ያገለግላል',  # Serves/Used for
        'አካባቢዎች',  # Areas
        'በብዛት',   # In quantity/Mostly
        'የሚሰራ',   # That is made/Working
        'ያስፈልጋል',  # Is needed
        'ያላቸው',   # That they have
        'አለበት',   # Must/Should
        'ይሰጣሉ',   # They give
        'ነው',      # Is
        'እና',      # And
        'ወይም',    # Or
        'ላይ',      # On
        'ውስጥ'     # Inside
    ]),
    
    "Azerbaijani": set([
        'üçün',      # for
        'olunur',    # is done/made
        'adətən',    # usually
        'hansı',     # which
        'necə',      # how
        'istifadə',  # use (part of 'is used')
        'edir',      # does
        'daha',      # more
        'edilir',    # is done
        'olur',      # happens/is
        'kimi',      # like/as
        'bəzən',     # sometimes
        'lazımdır',  # is necessary
        'etmək',     # to do
        'vacibdir',  # is important
        'xüsusi',    # special
        'müxtəlif',  # different
        'böyük',     # big
        'edirlər',   # they do
        'nədir',     # what is
        'verilir',   # is given
        'sonra',     # after
        'olaraq',    # as
        'olsun',     # let it be
        'əsas',      # main
        'təklif',    # offer (part of 'is offered')
        'bəli',      # yes
        'bilər',     # can/might
        'yeni',      # new
        'populyardır', # is popular
        'təşkil',    # organize (part of 'is organized')
        'bəzi',      # some
        'qeyd',      # note (part of 'is celebrated')
        'onlar',     # they
        'geniş',     # wide
        'xüsusilə',  # especially
        'yaxşı',     # good
        'üstünlük',  # preference
        'kömək',     # help
        'və',        # and
        'bir',       # one/a
        'bu',        # this
        'ilə'        # with
    ]),
    
    "Assamese": set([
        'ধৰণৰ',  # Type of
        'আগবঢ',  # Offer/Proceed (Generic root)
        'ওচৰত',  # Nearby
        'এইখন',  # This one
        'ইখনক',  # This one (obj)
        'ওপৰত',  # Above/On
        'এজনক',  # One person
        'সহজলভ', # Available (Generic)
        'বৰঙণ',  # Contribution (Generic)
        'এইদৰ',  # Like this
        'আৰু',   # And
        'হয়',    # Is
        'বা',    # Or
        'কি'     # What
    ])
}

for i, lang in enumerate(["Amharic", "Azerbaijani", "Assamese", "English"]):
    ax = axes[i]
    if lang in DATA and DATA[lang]["synth"] is not None:
        df = DATA[lang]["synth"]
        text = " ".join(df['text']).lower()
        tokens = [w for w in re.findall(r'\w+', text) if len(w) > 3 and w not in STOPWORDS[lang]]
        common = Counter(tokens).most_common(10)
        
        if common:
            words, counts = zip(*common)
            sns.barplot(x=list(counts), y=list(words), ax=ax, palette="viridis")
            ax.set_title(f"{lang} Top Words", fontsize=14)
            ax.set_xlabel("Frequency")
            
            if lang == "Amharic" and amharic_prop:
                ax.set_yticklabels(words, fontproperties=amharic_prop, fontsize=12)
            elif lang == "Assamese" and assamese_prop:
                ax.set_yticklabels(words, fontproperties=assamese_prop, fontsize=12)
            else:
                ax.set_yticklabels(words, fontsize=10)
    else:
        ax.text(0.5, 0.5, "Data Not Available", ha='center')
        ax.axis('off')

plt.tight_layout()
plt.savefig("top_words_grid.png")
print("Saved top_words_grid.png")

# PRINT TOP 50 WORDS
print("TOP 50 WORDS PER LANGUAGE")

for lang in ["Amharic", "Azerbaijani", "Assamese", "English"]:
    if lang in DATA and DATA[lang]["synth"] is not None:
        print(f"\n--- {lang} ---")
        df = DATA[lang]["synth"]
        text = " ".join(df['text']).lower()
        # Using same tokenization logic as plots
        tokens = [w for w in re.findall(r'\w+', text) if len(w) > 3 and w not in STOPWORDS[lang]]
        common_50 = Counter(tokens).most_common(50)
        
        for rank, (word, count) in enumerate(common_50, 1):
            print(f"{rank}. {word} ({count})")