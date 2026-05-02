import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
import nltk
import re

import warnings
warnings.filterwarnings('ignore')

def clean_text(text):
    if not isinstance(text, str):
        return ""
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    return text.lower().strip()

def run_nlp_pipeline(df):
    """
    Phase 4 & 7: NLP Integration and Evaluation run on YouTube Telecom data.
    """
    print("--- Running NLP Integration and Evaluation (Phase 4 & 7) ---")
    
    # Text cleaning
    df['clean_text'] = df['comment'].apply(clean_text)
    
    # VADER Sentiment Analysis for feature/label check
    analyzer = SentimentIntensityAnalyzer()
    df['vader_score'] = df['clean_text'].apply(lambda x: analyzer.polarity_scores(x)['compound'])
    
    # Determine target sentiment if missing or create a pseudo metric
    if 'sentiment' not in df.columns or df['sentiment'].isnull().values.all():
        df['sentiment'] = df['vader_score'].apply(lambda x: 'Positive' if x > 0.05 else ('Negative' if x < -0.05 else 'Neutral'))
    
    # TF-IDF Vectorization
    tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
    X = tfidf.fit_transform(df['clean_text'])
    y = df['sentiment']
    
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # ML Models for text classification
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Naive Bayes': MultinomialNB(),
        'SVM': SVC(kernel='linear')
    }
    
    results = []
    trained_models = {}
    
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        
        acc = accuracy_score(y_test, y_pred)
        # Handle multiclass precision/recall by using 'weighted' averaging
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        
        results.append({
            'Model': name,
            'Accuracy': acc,
            'Precision': prec,
            'Recall': rec,
            'F1-Score': f1
        })
        trained_models[name] = model

    results_df = pd.DataFrame(results)
    results_df.to_csv("data/nlp_results.csv", index=False)
    
    # Get best model based on F1-Score
    best_model_name = results_df.loc[results_df['F1-Score'].idxmax()]['Model']
    print("NLP Models Evaluated. Results saved to data/nlp_results.csv")
    print(f"Best Text Classification Model: {best_model_name}")
    
    return results_df, tfidf, trained_models[best_model_name]
