import pandas as pd
import nltk
import re
import string
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
import joblib

nltk.download('stopwords')
nltk.download('wordnet')

df = pd.read_csv("climate_change_tweets.csv")   # your dataset

stop_words = set(stopwords.words('english'))
lemm = WordNetLemmatizer()

def clean(text):
    text = text.lower()
    text = re.sub(r"http\S+|www\S+","", text)
    text = re.sub(r"@\w+","", text)
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = " ".join([lemm.lemmatize(w) for w in text.split() if w not in stop_words])
    return text

df["clean"] = df["text"].apply(clean)

tfidf = TfidfVectorizer(max_features=5000)
X = tfidf.fit_transform(df["clean"])
y = df["sentiment"]

Xtrain, Xtest, ytrain, ytest = train_test_split(X, y, test_size=0.2)

model = LogisticRegression()
model.fit(Xtrain, ytrain)

joblib.dump(model, "sentiment_model.pkl")
joblib.dump(tfidf, "tfidf.pkl")

print("Model Training Completed.")
