import os
import re
import pickle

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score


def clean_text(text):
    """Lowercase, remove punctuation and numeric tokens."""
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def load_data(file_path="SMSSpamCollection.csv"):
    """Load SMS Spam dataset supporting both CSV and TSV format."""
    if not os.path.isfile(file_path):
        raise FileNotFoundError(
            f"Data file not found: {file_path}. Place your dataset as SMSSpamCollection.csv here."
        )

    # Read as CSV with proper quoting
    df = pd.read_csv(file_path, sep=',', quotechar='"')

    # normalize columns
    if df.shape[1] == 2:
        if "label" not in df.columns or "message" not in df.columns:
            df.columns = ["label", "message"]
    else:
        raise ValueError("Expected 2 columns in data: label and message")

    df = df.dropna().reset_index(drop=True)
    df["label"] = df["label"].map(lambda x: str(x).strip().lower())
    return df


def train():
    print("Loading dataset...")
    data = load_data("SMSSpamCollection.csv")

    print("Preprocessing text...")
    data["clean_message"] = data["message"].apply(clean_text)

    print("Converting labels to binary...")
    y = np.where(data["label"] == "spam", 1, 0)

    print("Creating TF-IDF vectorizer...")
    # Use built-in TF-IDF preprocessor and stopwords; message text is already cleaned.
    vectorizer = TfidfVectorizer(stop_words="english")

    X = vectorizer.fit_transform(data["clean_message"])

    print("Splitting train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print("Training Multinomial Naive Bayes model...")
    model = MultinomialNB()
    model.fit(X_train, y_train)

    print("Evaluating model...")
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Model accuracy on test set: {accuracy:.4f}")

    print("Saving model and vectorizer...")
    with open("model.pkl", "wb") as model_file:
        pickle.dump(model, model_file)

    with open("vectorizer.pkl", "wb") as vec_file:
        pickle.dump(vectorizer, vec_file)

    print("Training complete. Output saved to model.pkl and vectorizer.pkl")


if __name__ == "__main__":
    train()