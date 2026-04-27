# app.py
import pickle
import os
import re
import nltk
from flask import Flask, request, jsonify, render_template
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Download NLTK data (runs once)
nltk.download('stopwords', quiet=True)
nltk.download('punkt', quiet=True)

app = Flask(__name__)

# ─── Text Preprocessing (same as training) ────────────────────────────
stemmer = PorterStemmer()
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = str(text).lower()
    text = re.sub(r'http\S+|www\S+', '', text)
    text = re.sub(r'@\w+|#\w+', '', text)
    text = re.sub(r'[^a-z\s]', '', text)
    text = re.sub(r'\s+', ' ', text).strip()
    tokens = text.split()
    tokens = [stemmer.stem(w) for w in tokens if w not in stop_words]
    return ' '.join(tokens)

# ─── Load Models ──────────────────────────────────────────────────────
def load_models():
    models = {}
    try:
        with open('models/bully_model.pkl', 'rb') as f:
            models['bully_model'] = pickle.load(f)
        with open('models/bully_vectorizer.pkl', 'rb') as f:
            models['bully_vectorizer'] = pickle.load(f)
        print("✅ Cyberbullying model loaded")
    except FileNotFoundError:
        print("⚠️  Bullying model not found. Run train_models.py first!")
        models['bully_model'] = None
        models['bully_vectorizer'] = None

    try:
        with open('models/dep_model.pkl', 'rb') as f:
            models['dep_model'] = pickle.load(f)
        with open('models/dep_vectorizer.pkl', 'rb') as f:
            models['dep_vectorizer'] = pickle.load(f)
        print("✅ Depression model loaded")
    except FileNotFoundError:
        print("⚠️  Depression model not found. Run train_models.py first!")
        models['dep_model'] = None
        models['dep_vectorizer'] = None

    return models

MODELS = load_models()

# ─── Risk Logic ────────────────────────────────────────────────────────
# Actual classes from Kaggle cyberbullying dataset:
# not_cyberbullying, age, gender, religion, ethnicity, other_cyberbullying
BULLYING_RISK_MAP = {
    # No risk
    'not_cyberbullying':    0,
    'not bullying':         0,
    # Moderate risk — targeted by identity
    'age':                  1,
    'gender':               1,
    'religion':             1,
    # High risk — explicit hate / ethnicity / general bullying
    'ethnicity':            2,
    'other_cyberbullying':  2,   # ← was missing (bug fix!)
    'cyberbullying':        2,   # kept for backwards compat
}

def get_risk_level(bully_label, dep_label, dep_prob):
    bully_score = BULLYING_RISK_MAP.get(bully_label.lower(), 1)  # default 1 if unknown

    dep_score = (
        2 if (dep_label in ['depressed', 'depression', '1', 'Depressed'] and dep_prob > 0.6) else
        1 if (dep_label in ['depressed', 'depression', '1', 'Depressed'] and dep_prob > 0.35) else
        0
    )

    total = bully_score + dep_score

    if total >= 3:
        return 'high'
    elif total >= 1:
        return 'moderate'
    else:
        return 'low'

def get_advice(risk, bully_label, dep_label):
    b = bully_label.lower()

    if risk == 'high':
        if b not in ('not_cyberbullying', 'not bullying'):
            return (
                "⚠️ This content contains cyberbullying patterns. "
                "If you are the target, please report this to the platform and consider reaching out "
                "to a trusted adult or counselor. You are not alone."
            )
        return (
            "🔴 High risk signals detected. If you are experiencing these feelings, "
            "please talk to someone you trust or contact a mental health helpline immediately. "
            "iCall India: 9152987821 | Vandrevala Foundation: 1860-2662-345"
        )

    elif risk == 'moderate':
        return (
            "🟡 Some concerning signals found. Monitor this content and check in with "
            "the person if possible. Encourage open conversation and professional support if needed."
        )

    else:
        return (
            "✅ No significant harmful content detected. Content appears safe based on our analysis. "
            "Always remember that AI analysis is not 100% perfect."
        )

# ─── Routes ────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        if not data or 'text' not in data:
            return jsonify({'error': 'No text provided'}), 400

        raw_text = data['text'].strip()
        if not raw_text:
            return jsonify({'error': 'Empty text'}), 400

        cleaned = preprocess(raw_text)

        # ── Cyberbullying Prediction ──
        if MODELS['bully_model'] and MODELS['bully_vectorizer']:
            bully_vec = MODELS['bully_vectorizer'].transform([cleaned])
            bully_label = MODELS['bully_model'].predict(bully_vec)[0]
            bully_proba = MODELS['bully_model'].predict_proba(bully_vec)[0]
            bully_classes = MODELS['bully_model'].classes_
            bully_probs = {str(c): round(float(p), 4) for c, p in zip(bully_classes, bully_proba)}
        else:
            bully_label = 'not_cyberbullying'
            bully_probs = {'not_cyberbullying': 1.0}

        # ── Depression Prediction ──
        if MODELS['dep_model'] and MODELS['dep_vectorizer']:
            dep_vec = MODELS['dep_vectorizer'].transform([cleaned])
            dep_label_raw = MODELS['dep_model'].predict(dep_vec)[0]
            dep_proba = MODELS['dep_model'].predict_proba(dep_vec)[0]
            dep_classes = MODELS['dep_model'].classes_

            label_map = {0: 'Not Depressed', 1: 'Depressed', '0': 'Not Depressed', '1': 'Depressed'}
            dep_label = label_map.get(dep_label_raw, str(dep_label_raw))
            dep_probs_raw = {str(c): round(float(p), 4) for c, p in zip(dep_classes, dep_proba)}
            dep_probs = {label_map.get(k, k): v for k, v in dep_probs_raw.items()}

            dep_conf = dep_probs_raw.get('1', dep_probs_raw.get(1, 0.0))
        else:
            dep_label = 'Not Depressed'
            dep_probs = {'Not Depressed': 1.0}
            dep_conf = 0.0

        # ── Risk & Advice ──
        risk = get_risk_level(bully_label, dep_label, dep_conf)
        advice = get_advice(risk, bully_label, dep_label)

        risk_messages = {
            'low':      'Content appears safe. No significant harmful patterns detected.',
            'moderate': 'Some concerning signals found. Review recommended.',
            'high':     'High risk content detected. Immediate attention may be needed.'
        }

        return jsonify({
            'bullying': {
                'label': bully_label.replace('_', ' ').title(),
                'probabilities': bully_probs
            },
            'depression': {
                'label': dep_label,
                'probabilities': dep_probs
            },
            'risk_level': risk,
            'risk_message': risk_messages[risk],
            'advice': advice
        })

    except Exception as e:
        print(f"Error: {e}")
        return jsonify({'error': str(e)}), 500

# ─── Run ───────────────────────────────────────────────────────────────
if __name__ == '__main__':
    app.run(debug=True, port=5000)