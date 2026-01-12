from flask import Flask, render_template, request
import joblib
import matplotlib.pyplot as plt
import io
import base64

app = Flask(__name__)

# Load model
model = joblib.load("sentiment_model.pkl")
vectorizer = joblib.load("tfidf.pkl")

# In-memory CAI counters (simple & safe)
sentiment_count = {
    "Positive": 0,
    "Neutral": 0,
    "Negative": 0
}

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form["text"]

    vec = vectorizer.transform([text])
    probs = model.predict_proba(vec)[0]
    classes = model.classes_

    prob_dict = dict(zip(classes, probs))

    if max(prob_dict.values()) >= 0.45:
        sentiment = max(prob_dict, key=prob_dict.get)
        score = prob_dict[sentiment]
    else:
        sentiment = "Neutral"
        score = prob_dict.get("Neutral", max(prob_dict.values()))

    # Update CAI count
    sentiment_count[sentiment] += 1

    # Emoji mapping
    emoji_map = {
        "Positive": "🌿",
        "Negative": "🔥",
        "Neutral": "🌥"
    }

    return render_template(
        "result.html",
        text=text,
        sentiment=sentiment,
        emoji=emoji_map[sentiment],
        score=round(score, 2)
    )

@app.route("/cai")
def cai():
    # CAI = percentage of positive awareness
    total = sum(sentiment_count.values())
    if total == 0:
        total = 1

    values = list(sentiment_count.values())
    labels = list(sentiment_count.keys())

    # Create graph
    plt.figure(figsize=(6,4))
    plt.bar(labels, values)
    plt.title("Climate Awareness Index (CAI)")
    plt.xlabel("Sentiment")
    plt.ylabel("Count")

    img = io.BytesIO()
    plt.savefig(img, format="png")
    img.seek(0)
    plt.close()

    graph_url = base64.b64encode(img.getvalue()).decode()

    cai_score = round((sentiment_count["Positive"] / total) * 100, 2)

    return render_template(
        "cai.html",
        graph_url=graph_url,
        cai_score=cai_score
    )

if __name__ == "__main__":
    app.run(debug=True)
