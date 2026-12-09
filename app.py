from flask import Flask, render_template, request, send_file
import pandas as pd
import re
import os
from collections import Counter

from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


app = Flask(__name__)

UPLOAD_FOLDER = "uploads"

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

stemmer = PorterStemmer()

analyzer = SentimentIntensityAnalyzer()


# Text preprocessing
def clean_text(text):

    text = str(text)

    # Lowercase
    text = text.lower()

    # Remove punctuation
    text = re.sub(r'[^a-z\s]', '', text)

    # Tokenization
    words = text.split()

    # Stopword removal
    stopwords = TfidfVectorizer(stop_words='english').get_stop_words()

    words = [word for word in words if word not in stopwords]

    # Stemming
    words = [stemmer.stem(word) for word in words]

    return " ".join(words)


# Sentiment analysis
def predict_sentiment(text):

    score = analyzer.polarity_scores(str(text))

    compound = score['compound']

    if compound >= 0.05:
        sentiment = "Positive"

    elif compound <= -0.05:
        sentiment = "Negative"

    else:
        sentiment = "Neutral"

    return sentiment


@app.route("/", methods=["GET", "POST"])
def index():

    if request.method == "POST":

        file = request.files["file"]

        if file.filename == "":
            return "Please upload a CSV file"

        if not file.filename.lower().endswith(".csv"):
            return "Please upload a CSV file only"

        filepath = os.path.join(
            app.config["UPLOAD_FOLDER"],
            file.filename
        )

        file.save(filepath)

        # Read dataset
        df = pd.read_csv(filepath)

        # Automatically identify text column
        text_column = request.form.get("text_column")

        if not text_column or text_column not in df.columns:

            possible_columns = [
                col for col in df.columns
                if any(word in col.lower()
                       for word in ["review", "text", "comment"])
            ]

            if possible_columns:
                text_column = possible_columns[0]
            else:
                return "No review text column found"

        # Remove missing reviews
        df = df.dropna(subset=[text_column]).copy()

        # Text preprocessing
        df["Cleaned_Text"] = df[text_column].apply(clean_text)

        # Sentiment prediction
        df["Sentiment"] = df[text_column].apply(
            predict_sentiment
        )

        # Sentiment count
        sentiment_counts = df["Sentiment"].value_counts().to_dict()

        positive = sentiment_counts.get("Positive", 0)
        negative = sentiment_counts.get("Negative", 0)
        neutral = sentiment_counts.get("Neutral", 0)

        # Word frequency
        all_words = " ".join(df["Cleaned_Text"]).split()

        word_frequency = Counter(all_words).most_common(15)

        # TF-IDF
        vectorizer = TfidfVectorizer(max_features=15)

        tfidf_matrix = vectorizer.fit_transform(
            df["Cleaned_Text"]
        )

        tfidf_words = vectorizer.get_feature_names_out()

        tfidf_scores = tfidf_matrix.mean(axis=0).A1

        tfidf_results = sorted(
            zip(tfidf_words, tfidf_scores),
            key=lambda x: x[1],
            reverse=True
        )

        # Save processed dataset
        output_path = os.path.join(
            UPLOAD_FOLDER,
            "processed_reviews.csv"
        )

        df.to_csv(output_path, index=False)

        # Display results
        return render_template(
            "index.html",
            results=True,
            total=len(df),
            positive=positive,
            negative=negative,
            neutral=neutral,
            words=word_frequency,
            tfidf=tfidf_results,
            tables=df.head(20).to_html(
                classes="table",
                index=False
            )
        )

    return render_template("index.html", results=False)


@app.route("/download")
def download():

    return send_file(
        os.path.join(UPLOAD_FOLDER, "processed_reviews.csv"),
        as_attachment=True
    )


if __name__ == "__main__":
    app.run(debug=True)