import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score

data = {
    "text": [
        "Climate change is real",
        "Global warming is a serious issue",
        "We must save the environment",
        "Renewable energy is the future",
        "Climate change causes floods",
        "Deforestation harms climate",
        "Climate change is fake",
        "Global warming is a hoax",
        "Climate policies are useless",
        "No climate crisis exists",
        "Environmental rules hurt economy",
        "Climate science is exaggerated"
        # NEUTRAL (ADD MORE)
        "Climate change is a global issue",
        "Climate policies were discussed today",
        "The report mentions climate change",
        "Climate data was released",
        "Climate change is being studied",
        "Experts released a climate report"

    ],
    "sentiment": [
        "Positive","Positive","Positive","Positive","Neutral","Negative",
        "Negative","Negative","Negative","Negative","Negative","Negative"
    ]
}

df = pd.DataFrame(data)

X = df["text"]
y = df["sentiment"]

vectorizer = TfidfVectorizer(stop_words="english")
X_vec = vectorizer.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(
    X_vec, y, test_size=0.25, random_state=42
)

model = MultinomialNB()
model.fit(X_train, y_train)

accuracy = accuracy_score(y_test, model.predict(X_test))

print("Accuracy:", accuracy)

joblib.dump(model, "sentiment_model.pkl")
joblib.dump(vectorizer, "tfidf.pkl")

print("Model & TF-IDF saved successfully!")