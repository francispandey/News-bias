import os
import time
import string
import pandas as pd
import requests
from bs4 import BeautifulSoup
from urllib.parse import urlparse, urlunparse
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
import joblib
import argparse

# --- Download NLTK resources if not already ---
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

# --- Initialize stopwords and lemmatizer ---
stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

# --- Step 1: Scrape Articles ---
def clean_url(url):
    parsed = urlparse(url)
    return urlunparse(parsed._replace(query=""))  # remove query params

def scrape_article_generic(url):
    headers = {'User-Agent': 'Mozilla/5.0'}
    try:
        response = requests.get(url, headers=headers, timeout=10)
        response.raise_for_status()
        soup = BeautifulSoup(response.text, 'html.parser')
        paragraphs = soup.find_all('p')
        return ' '.join(p.get_text() for p in paragraphs).strip()
    except Exception as e:
        print(f"Error scraping {url}: {e}")
        return ""

def build_dataset(csv_path):
    df_urls = pd.read_csv(csv_path)
    data = []

    for _, row in df_urls.iterrows():
        url, bias = row.get('Link'), row.get('Bias')
        if pd.isna(url) or pd.isna(bias):
            continue
        clean = clean_url(url)
        print(f"Scraping {clean} with label {bias}")
        article_text = scrape_article_generic(clean)
        if article_text:
            data.append({"cleaned_text": article_text, "bias_label": bias})
        else:
            print(f"No content found for {clean}")
        time.sleep(1)  # polite delay

    df_out = pd.DataFrame(data)
    df_out.to_csv("cleaned_articles.csv", index=False)
    print("✅ cleaned_articles.csv saved")
    return df_out

# --- Step 2: Clean Text and Normalize Labels ---
def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ''.join([c for c in text if not c.isdigit()])
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return ' '.join(words)

def normalize_bias_label(label):
    label = str(label).lower()
    if 'lean left' in label or 'left' in label:
        return 'Left'
    elif 'lean right' in label or 'right' in label:
        return 'Right'
    elif 'center' in label or 'neutral' in label:
        return 'Center'
    else:
        return label.title()

def clean_and_normalize(input_csv="cleaned_articles.csv", output_csv="cutclean.csv"):
    if not os.path.exists(input_csv):
        raise FileNotFoundError(f"{input_csv} not found. You need to scrape articles first or provide a CSV.")
    
    df = pd.read_csv(input_csv, encoding='latin1', low_memory=False)
    df = df.dropna(subset=['cleaned_text', 'bias_label'])

    df['cleaned_text'] = df['cleaned_text'].astype(str).apply(clean_text)
    df['bias_label'] = df['bias_label'].apply(normalize_bias_label)

    df.to_csv(output_csv, index=False)
    print(f"✅ Cleaned and normalized data saved to {output_csv}")
    return df

# --- Step 3: Train Model ---
def train_model(csv_path="cutclean.csv"):
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"{csv_path} not found. Run cleaning first.")
    
    df = pd.read_csv(csv_path, low_memory=False)
    df = df.dropna(subset=['cleaned_text', 'bias_label'])

    X_text = df['cleaned_text']
    y = df['bias_label']

    vectorizer = TfidfVectorizer(max_features=5000)
    X = vectorizer.fit_transform(X_text)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))

    joblib.dump(model, "bias_classifier.joblib")
    joblib.dump(vectorizer, "tfidf_vectorizer.joblib")
    print("✅ Model and vectorizer saved!")

# --- Main workflow ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--scrape', action='store_true', help='Scrape new articles from the URLs in CSV')
    args = parser.parse_args()

    if args.scrape:
        build_dataset("Political_Bias.csv")
    else:
        print("Skipping scraping, using existing cleaned_articles.csv")

    clean_and_normalize()
    train_model()
