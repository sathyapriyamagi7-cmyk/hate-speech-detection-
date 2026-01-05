import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
import pickle

data = {
    "text": [
        # TOXIC
        "i hate you",
        "you are stupid",
        "go die",
        "shut up idiot",
        "you are useless",
        "you are disgusting",
        "i will kill you",
        "worst person ever",
        "you are bad",
        "i despise you",

        # GOOD
        "i love you",
        "you are amazing",
        "have a nice day",
        "great work",
        "you are kind",
        "thank you",
        "excellent job",
        "well done",
        "happy to help",
        "you are wonderful"
    ],
    "label": [
        1,1,1,1,1,1,1,1,1,1,
        0,0,0,0,0,0,0,0,0,0
    ]
}

df = pd.DataFrame(data)

vectorizer = TfidfVectorizer(
    ngram_range=(1, 2),
    stop_words="english"
)

X = vectorizer.fit_transform(df["text"])
y = df["label"]

model = LogisticRegression(
    max_iter=2000,
    class_weight="balanced"
)

model.fit(X, y)

pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(vectorizer, open("vectorizer.pkl", "wb"))

print("✅ Model trained and saved successfully")
