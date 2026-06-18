import os
import pickle
import re

from flask import Flask, render_template, request

app = Flask(__name__)

MODEL_PATH = "model.pkl"
VECTORIZER_PATH = "vectorizer.pkl"


def load_artifacts():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(VECTORIZER_PATH):
        raise FileNotFoundError(
            "Model or vectorizer not found. Run train_model.py first to create model.pkl and vectorizer.pkl."
        )

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    with open(VECTORIZER_PATH, "rb") as f:
        vectorizer = pickle.load(f)

    return model, vectorizer


model, vectorizer = load_artifacts()


def preprocess_message(message: str) -> str:
    # Match the training pipeline's cleaning logic
    text = str(message).lower().strip()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    message = request.form.get("message", "").strip()

    if not message:
        return render_template(
            "index.html",
            alert="Please enter a message before submitting.",
            alert_type="danger",
        )

    clean_message = preprocess_message(message)
    message_vector = vectorizer.transform([clean_message])

    prediction = model.predict(message_vector)[0]
    proba = model.predict_proba(message_vector)[0]

    # Ensure we handle edge cases where the model may have been trained with one class
    classes = list(model.classes_)
    class_prob = dict(zip(classes, proba))
    spam_proba = float(class_prob.get(1, 0.0))
    not_spam_proba = float(class_prob.get(0, 0.0))

    # If class labels were string labeled by some pipeline, fallback
    if spam_proba == 0.0 and "spam" in class_prob:
        spam_proba = float(class_prob.get("spam", 0.0))
        not_spam_proba = float(class_prob.get("ham", 0.0))

    if prediction == 1 or (prediction == "spam"):
        status = "Spam ❌"
        color = "danger"
        confidence = spam_proba * 100
    else:
        status = "Not Spam ✅"
        color = "success"
        confidence = not_spam_proba * 100

    return render_template(
        "index.html",
        message=message,
        result=status,
        confidence=f"{confidence:.2f}%",
        badge_color=color,
        spam_prob=f"{spam_proba * 100:.2f}%",
        not_spam_prob=f"{(1 - spam_proba) * 100:.2f}%",
    )


if __name__ == "__main__":
    app.run(debug=True)