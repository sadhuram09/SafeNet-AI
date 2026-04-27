# train_models.py
import pandas as pd
import numpy as np
import pickle
import os
import nltk
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

# Download NLTK data
nltk.download('stopwords')
nltk.download('punkt')

# Create models directory
os.makedirs('models', exist_ok=True)

# ─── Text Preprocessing ────────────────────────────────────────────────
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)       # remove URLs
    text = re.sub(r'@\w+|#\w+', '', text)             # remove @mentions, #hashtags
    text = re.sub(r'[^a-z\s]', '', text)              # keep only letters
    text = re.sub(r'\s+', ' ', text).strip()          # remove extra spaces
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words]
    return ' '.join(tokens)


# ════════════════════════════════════════════════════════════════════════
# CYBERBULLYING MODEL
# ════════════════════════════════════════════════════════════════════════
print("\n" + "="*50)
print("TRAINING CYBERBULLYING MODEL")
print("="*50)

# -- Load dataset --
# Download from: https://www.kaggle.com/datasets/andrewmvd/cyberbullying-classification
# Save as: cyberbullying_tweets.csv  (columns: tweet_text, cyberbullying_type)
try:
    df_bully = pd.read_csv('cyberbullying_tweets.csv')
    print(f"Loaded cyberbullying dataset: {len(df_bully)} rows")
    print(f"Columns: {df_bully.columns.tolist()}")
    print(f"Classes: {df_bully['cyberbullying_type'].value_counts().to_dict()}")
except FileNotFoundError:
    print("⚠️  cyberbullying_tweets.csv not found!")
    print("Creating a small DEMO dataset for testing...")
    demo_data = {
        'tweet_text': [
            "You are such a worthless loser nobody likes you",
            "I hate you so much you should disappear forever",
            "Go back to your country you don't belong here",
            "Women are too emotional to be in leadership",
            "People your age don't understand technology",
            "Had a great day with friends at the park!",
            "Just finished reading an amazing book today",
            "The weather is so beautiful this morning",
            "Excited about my new project at work",
            "Loving this new recipe I tried today",
            "You stupid idiot why are you even alive",
            "Nobody wants to hear your opinions shut up",
            "Your religion is a joke and so are you",
            "Old people like you should just retire already",
            "That ethnic food smells disgusting like your culture",
        ] * 10,  # repeat to have more data
        'cyberbullying_type': [
            'cyberbullying', 'cyberbullying', 'ethnicity', 'gender', 'age',
            'not_cyberbullying', 'not_cyberbullying', 'not_cyberbullying',
            'not_cyberbullying', 'not_cyberbullying',
            'cyberbullying', 'cyberbullying', 'religion', 'age', 'ethnicity',
        ] * 10
    }
    df_bully = pd.DataFrame(demo_data)
    print(f"Demo dataset created: {len(df_bully)} rows")

# -- Preprocess --
print("Preprocessing text...")
df_bully['clean_text'] = df_bully['tweet_text'].apply(preprocess)

# -- Train/Test Split --
X_b = df_bully['clean_text']
y_b = df_bully['cyberbullying_type']
X_b_train, X_b_test, y_b_train, y_b_test = train_test_split(
    X_b, y_b, test_size=0.2, random_state=42, stratify=y_b
)

# -- Vectorize --
print("Vectorizing (TF-IDF)...")
bully_vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2), min_df=2)
X_b_train_vec = bully_vectorizer.fit_transform(X_b_train)
X_b_test_vec = bully_vectorizer.transform(X_b_test)

# -- Train --
print("Training Logistic Regression...")
bully_model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
bully_model.fit(X_b_train_vec, y_b_train)

# -- Evaluate --
y_b_pred = bully_model.predict(X_b_test_vec)
acc_b = accuracy_score(y_b_test, y_b_pred)
f1_b = f1_score(y_b_test, y_b_pred, average='weighted')
print(f"\n✅ Bullying Model Accuracy: {acc_b:.4f}")
print(f"✅ Bullying Model F1 Score: {f1_b:.4f}")
print("\nClassification Report:")
print(classification_report(y_b_test, y_b_pred))

# -- Save --
with open('models/bully_model.pkl', 'wb') as f:
    pickle.dump(bully_model, f)
with open('models/bully_vectorizer.pkl', 'wb') as f:
    pickle.dump(bully_vectorizer, f)
print("💾 Bullying model saved to models/")


# ════════════════════════════════════════════════════════════════════════
# DEPRESSION MODEL
# ════════════════════════════════════════════════════════════════════════
print("\n" + "="*50)
print("TRAINING DEPRESSION MODEL")
print("="*50)

# -- Load dataset --
# Download from: https://www.kaggle.com/datasets/gargmanas/sentimental-analysis-for-tweets
# OR: https://www.kaggle.com/datasets/infamouscoder/depression-reddit-cleaned
# Save as: depression_tweets.csv  (columns: clean_text, is_depression)
try:
    df_dep = pd.read_csv('depression_tweets.csv')
    print(f"Loaded depression dataset: {len(df_dep)} rows")
    print(f"Columns: {df_dep.columns.tolist()}")

    # Normalize column names if needed
    if 'text' in df_dep.columns and 'clean_text' not in df_dep.columns:
        df_dep.rename(columns={'text': 'clean_text'}, inplace=True)
    if 'label' in df_dep.columns and 'is_depression' not in df_dep.columns:
        df_dep.rename(columns={'label': 'is_depression'}, inplace=True)

    print(f"Classes: {df_dep['is_depression'].value_counts().to_dict()}")
except FileNotFoundError:
    print("⚠️  depression_tweets.csv not found!")
    print("Creating a small DEMO dataset for testing...")
    demo_dep = {
        'clean_text': [
            "I haven't left my room in days I feel so empty",
            "Everything feels pointless I don't see the purpose of going on",
            "I'm so tired all the time I can't even get out of bed",
            "Nobody cares if I exist or not I'm completely invisible",
            "I feel like a burden to everyone around me",
            "Had an amazing day at the beach with my family!",
            "Just got promoted at work feeling so grateful",
            "Went for a run today feeling energetic and happy",
            "Cooking a new recipe for dinner tonight so excited",
            "Meeting old friends tomorrow can't wait",
            "I cry every night and I don't even know why anymore",
            "The darkness won't go away no matter what I do",
            "I used to love things but now nothing brings me joy",
            "Sleeping all day is the only escape I have",
            "I feel so alone even when I'm surrounded by people",
        ] * 10,
        'is_depression': [
            1, 1, 1, 1, 1,
            0, 0, 0, 0, 0,
            1, 1, 1, 1, 1,
        ] * 10
    }
    df_dep = pd.DataFrame(demo_dep)
    print(f"Demo dataset created: {len(df_dep)} rows")

# -- Preprocess --
print("Preprocessing text...")
df_dep['processed'] = df_dep['clean_text'].apply(preprocess)

# -- Encode labels --
df_dep['is_depression'] = df_dep['is_depression'].astype(int)

# -- Train/Test Split --
X_d = df_dep['processed']
y_d = df_dep['is_depression']
X_d_train, X_d_test, y_d_train, y_d_test = train_test_split(
    X_d, y_d, test_size=0.2, random_state=42, stratify=y_d
)

# -- Vectorize --
print("Vectorizing (TF-IDF)...")
dep_vectorizer = TfidfVectorizer(max_features=10000, ngram_range=(1,2), min_df=2)
X_d_train_vec = dep_vectorizer.fit_transform(X_d_train)
X_d_test_vec = dep_vectorizer.transform(X_d_test)

# -- Train --
print("Training Logistic Regression...")
dep_model = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
dep_model.fit(X_d_train_vec, y_d_train)

# -- Evaluate --
y_d_pred = dep_model.predict(X_d_test_vec)
acc_d = accuracy_score(y_d_test, y_d_pred)
f1_d = f1_score(y_d_test, y_d_pred, average='weighted')
print(f"\n✅ Depression Model Accuracy: {acc_d:.4f}")
print(f"✅ Depression Model F1 Score: {f1_d:.4f}")
print("\nClassification Report:")
print(classification_report(y_d_test, y_d_pred))

# -- Save --
with open('models/dep_model.pkl', 'wb') as f:
    pickle.dump(dep_model, f)
with open('models/dep_vectorizer.pkl', 'wb') as f:
    pickle.dump(dep_vectorizer, f)
print("💾 Depression model saved to models/")

print("\n" + "="*50)
print("✅ ALL MODELS TRAINED AND SAVED SUCCESSFULLY!")
print("="*50)
print("\nNow run: python app.py")