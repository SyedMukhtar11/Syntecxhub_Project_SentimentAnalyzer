import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm.notebook import tqdm
from nltk.sentiment import SentimentIntensityAnalyzer
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from scipy.special import softmax
import re

plt.style.use('ggplot')


df = pd.read_csv("")
ax = df["Score"].value_counts().sort_index().plot(
    kind="bar",
    title="Country Review By Stars",
    figsize=(10, 6)
)
ax.set_xlabel("Stars")
plt.show()

# Text preprocessing (NO NLTK)
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+|https\S+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

df["clean_text"] = df["Text"].apply(clean_text)

# --------------------
# VADER Sentiment
# --------------------
sia = SentimentIntensityAnalyzer()

res = {}
for _, row in tqdm(df.iterrows(), total=len(df)):
    res[row["Id"]] = sia.polarity_scores(row["clean_text"])

vaders = (
    pd.DataFrame(res)
    .T
    .reset_index()
    .rename(columns={"index": "Id"})
    .merge(df[["Id", "Score"]], on="Id")
)

sns.barplot(x="Score", y="compound", data=vaders)
plt.title("VADER Sentiment Analysis")
plt.show()

# --------------------
# RoBERTa Sentiment
# --------------------
MODEL = "cardiffnlp/twitter-roberta-base-sentiment"
tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForSequenceClassification.from_pretrained(MODEL)

def polarity_scores_roberta(text):
    encoded_text = tokenizer(
        text,
        return_tensors='pt',
        truncation=True,
        max_length=512
    )
    output = model(**encoded_text)
    scores = softmax(output.logits.detach().numpy()[0])
    return {
        'roberta_neg': scores[0],
        'roberta_neu': scores[1],
        'roberta_pos': scores[2]
    }

res = {}
for _, row in tqdm(df.iterrows(), total=len(df)):
    try:
        vader = sia.polarity_scores(row["clean_text"])
        vader = {f"vader_{k}": v for k, v in vader.items()}
        roberta = polarity_scores_roberta(row["Text"])  # raw text works best
        res[row["Id"]] = {**vader, **roberta}
    except RuntimeError:
        print(f"Broke for id {row['Id']}")

results_df = (
    pd.DataFrame(res)
    .T
    .reset_index()
    .rename(columns={"index": "Id"})
    .merge(df, on="Id")
)

# --------------------
# Pairplot
# --------------------
sns.pairplot(
    results_df,
    vars=[
        'vader_neg', 'vader_neu', 'vader_pos',
        'roberta_neg', 'roberta_neu', 'roberta_pos'
    ],
    hue='Score',
    palette='tab10'
)
plt.show()

# Edge case inspection
print("1★ — RoBERTa most positive")
print(results_df.query('Score == 1')
      .sort_values('roberta_pos', ascending=False)['Text'].values[0])

print("\n1★ — VADER most positive")
print(results_df.query('Score == 1')
      .sort_values('vader_pos', ascending=False)['Text'].values[0])

print("\n5★ — RoBERTa most negative")
print(results_df.query('Score == 5')
      .sort_values('roberta_neg', ascending=False)['Text'].values[0])

print("\n5★ — VADER most negative")
print(results_df.query('Score == 5')
      .sort_values('vader_neg', ascending=False)['Text'].values[0])

text=input("Enter the text to be reviewed: ")
reviewed=polarity_scores_roberta(text)
print("Polarity through  roberta model {reviewed}")