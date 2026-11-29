"""
Trains two NLP models on tickets.csv:
  1) Category classifier
  2) Priority classifier
Both use TF-IDF (1-2 grams) + Logistic Regression.
Saves: category_model.pkl, priority_model.pkl, tfidf_vectorizer.pkl, metrics.json
"""
import json
import re
import string

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


def clean_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)
    text = text.translate(str.maketrans("", "", string.punctuation))
    text = re.sub(r"\d+", "", text)
    return re.sub(r"\s+", " ", text).strip()


if __name__ == "__main__":
    df = pd.read_csv("tickets.csv")
    print(df.head(), "\nShape:", df.shape)

    df = df.dropna().drop_duplicates().reset_index(drop=True)
    print("\nCategory distribution:\n", df["category"].value_counts())
    print("\nPriority distribution:\n", df["priority"].value_counts())

    df["clean"] = df["message"].apply(clean_text)

    # stratify on the combined label so both targets stay balanced
    strat = df["category"] + "_" + df["priority"]
    X_train, X_test, yc_train, yc_test, yp_train, yp_test = train_test_split(
        df["clean"], df["category"], df["priority"],
        test_size=0.2, random_state=42, stratify=strat,
    )

    tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), sublinear_tf=True)
    Xtr = tfidf.fit_transform(X_train)
    Xte = tfidf.transform(X_test)

    cat_model = LogisticRegression(max_iter=1000, C=5)
    pri_model = LogisticRegression(max_iter=1000, C=5)
    cat_model.fit(Xtr, yc_train)
    pri_model.fit(Xtr, yp_train)

    metrics = {}
    for name, model, ytest in [("category", cat_model, yc_test), ("priority", pri_model, yp_test)]:
        pred = model.predict(Xte)
        acc = accuracy_score(ytest, pred)
        print(f"\n===== {name.upper()} MODEL =====")
        print("Accuracy:", round(acc, 4))
        print(classification_report(ytest, pred))
        print("Confusion matrix:\n", confusion_matrix(ytest, pred, labels=model.classes_))
        metrics[name] = {"accuracy": round(acc, 4), "classes": list(model.classes_)}

    joblib.dump(cat_model, "category_model.pkl")
    joblib.dump(pri_model, "priority_model.pkl")
    joblib.dump(tfidf, "tfidf_vectorizer.pkl")
    with open("metrics.json", "w") as f:
        json.dump(metrics, f)
    print("\nSaved models, vectorizer and metrics.json")
