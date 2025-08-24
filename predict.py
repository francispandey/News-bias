import string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
import joblib

# Download NLTK resources (only needed once)
nltk.download('stopwords')
nltk.download('wordnet')
nltk.download('omw-1.4')

stop_words = set(stopwords.words('english'))
lemmatizer = WordNetLemmatizer()

def clean_text(text):
    text = str(text).lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = ''.join([c for c in text if not c.isdigit()])
    words = text.split()
    words = [w for w in words if w not in stop_words]
    words = [lemmatizer.lemmatize(w) for w in words]
    return ' '.join(words)

def load_model_and_vectorizer(model_path="bias_classifier.joblib", vectorizer_path="tfidf_vectorizer.joblib"):
    model = joblib.load(model_path)
    vectorizer = joblib.load(vectorizer_path)
    return model, vectorizer

def predict_bias(article_text, model, vectorizer):
    cleaned = clean_text(article_text)
    features = vectorizer.transform([cleaned])
    prediction = model.predict(features)
    return prediction[0]

if __name__ == "__main__":
    # Load model & vectorizer
    model, vectorizer = load_model_and_vectorizer()

    # Example usage:
    sample_text = """
The U.S. Supreme Court has agreed to hear two pivotal cases challenging state laws banning transgender girls from participating in female school sports. These cases highlight a growing legal divide across federal courts regarding whether transgender individuals constitute a suspect class deserving heightened constitutional protections
    """
    pred = predict_bias(sample_text, model, vectorizer)
    print(f"Predicted Bias: {pred}")
