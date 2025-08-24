import os
import time
import pandas as pd
import spacy
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import joblib
import argparse

# --- Load spaCy model ---
try:
    nlp = spacy.load("en_core_web_sm")
except:
    import subprocess
    subprocess.run(["python", "-m", "spacy", "download", "en_core_web_sm"])
    nlp = spacy.load("en_core_web_sm")

# --- Text cleaning using spaCy ---
def clean_text_spacy(text):
    doc = nlp(str(text).lower())
    tokens = [token.lemma_ for token in doc if not token.is_stop and token.is_alpha]
    return ' '.join(tokens)

# --- Bias keyword lists ---
left_words = [
    'left', 'lean left', 'liberal', 'progressive', 'democrat', 'far-left',
    'workers', 'unions', 'climate justice', 'economic fairness', 'social welfare',
    'universal healthcare', 'racial equity', 'gender equality', 'lgbtq rights',
    'immigrant rights', 'income equality', 'wealth redistribution', 'environmental protection',
    'green energy', 'affordable housing', 'public education', 'minimum wage', 'social justice'
]

right_words = [
    'right', 'lean right', 'conservative', 'republican', 'far-right', 'small government',
    'free market', 'tax cuts', 'individual responsibility', 'law and order', 'traditional values',
    'religious freedom', 'gun rights', 'pro-business', 'border security', 'immigration control'
]

center_words = ['center', 'neutral', 'moderate', 'bipartisan', 'independent']

def normalize_bias_label(label):
    label = str(label).lower().strip()
    if any(word in label for word in left_words):
        return 'Left'
    elif any(word in label for word in right_words):
        return 'Right'
    elif any(word in label for word in center_words):
        return 'Center'
    else:
        return label.title()

# --- Clean and normalize dataset ---
def clean_and_normalize(input_csv="cleaned_articles.csv", output_csv="cutclean.csv"):
    if not os.path.exists(input_csv):
        print(f"{input_csv} not found. Provide a CSV.")
        return None

    df = pd.read_csv(input_csv, encoding='latin1', low_memory=False)
    df = df.dropna(subset=['cleaned_text', 'bias_label'])

    # Headline column may be missing
    if 'headline' in df.columns:
        df['headline'] = df['headline'].fillna('').apply(clean_text_spacy)
    else:
        df['headline'] = ''

    df['cleaned_text'] = df['cleaned_text'].astype(str).apply(clean_text_spacy)
    df['bias_label'] = df['bias_label'].apply(normalize_bias_label)
    df['combined_text'] = df['headline'] + ' ' + df['cleaned_text']

    # Balance dataset
    min_count = df['bias_label'].value_counts().min()
    balanced_df = pd.concat([df[df['bias_label'] == label].sample(min_count, random_state=42)
                             for label in df['bias_label'].unique()])
    balanced_df = balanced_df.sample(frac=1, random_state=42).reset_index(drop=True)

    balanced_df.to_csv(output_csv, index=False)
    print(f"✅ Cleaned, normalized, and balanced data saved to {output_csv}")
    return balanced_df

# --- Train / incremental learning model ---
def train_model(csv_path="cutclean.csv"):
    if not os.path.exists(csv_path):
        print(f"{csv_path} not found. Run cleaning first.")
        return

    df = pd.read_csv(csv_path, low_memory=False)
    df = df.dropna(subset=['combined_text', 'bias_label'])

    X_text = df['combined_text']
    y = df['bias_label']

    # Load or initialize vectorizer
    if os.path.exists("tfidf_vectorizer.joblib"):
        vectorizer = joblib.load("tfidf_vectorizer.joblib")
        X = vectorizer.transform(X_text)
    else:
        vectorizer = TfidfVectorizer(max_features=5000)
        X = vectorizer.fit_transform(X_text)
        joblib.dump(vectorizer, "tfidf_vectorizer.joblib")

    # Load or initialize model
    if os.path.exists("bias_classifier.joblib"):
        model = joblib.load("bias_classifier.joblib")
        model.partial_fit(X, y, classes=['Left', 'Right', 'Center'])
    else:
        model = SGDClassifier(loss='log', max_iter=1000)
        model.partial_fit(X, y, classes=['Left', 'Right', 'Center'])

    # Evaluate
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    y_pred = model.predict(X_test)
    print(classification_report(y_test, y_pred))

    # Save model
    joblib.dump(model, "bias_classifier.joblib")
    print("✅ Model and vectorizer saved!")

# --- Predict bias ---
def predict_bias(headline, article_text):
    if not os.path.exists("bias_classifier.joblib") or not os.path.exists("tfidf_vectorizer.joblib"):
        print("Model or vectorizer not found. Train first.")
        return None

    model = joblib.load("bias_classifier.joblib")
    vectorizer = joblib.load("tfidf_vectorizer.joblib")
    combined = clean_text_spacy(headline) + ' ' + clean_text_spacy(article_text)
    X_input = vectorizer.transform([combined])
    return model.predict(X_input)[0]

# --- Main workflow ---
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--predict', nargs=2, metavar=('HEADLINE', 'TEXT'), help='Predict bias from headline and text')
    parser.add_argument('--train', action='store_true', help='Train or incrementally update the model')
    args = parser.parse_args()

    if args.predict:
        headline, article_text = args.predict
        print(f"Predicted Bias: {predict_bias(headline, article_text)}")
        exit()

    if args.train:
        cutclean_df = clean_and_normalize()
        if cutclean_df is not None:
            train_model()
        else:
            print("No data to train.")
