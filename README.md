# SafeNet AI 🚀

AI-powered system to detect:
- Cyberbullying
- Depression signals
- Risk levels (Low / Moderate / High)

## Tech Stack
- Python
- Flask
- Scikit-learn
- NLP (TF-IDF + Logistic Regression)

## Features
- Dual model prediction (bullying + depression)
- Risk scoring engine
- Actionable advice system

## Setup

```bash
pip install -r requirements.txt
python train_models.py
python app.py
API Endpoint

POST /predict

{
"text": "sample input"
}


---

## 10. Final checklist (don’t ignore)

Before pushing, verify:

- ✔ models NOT uploaded  
- ✔ datasets optional (remove if large)  
- ✔ requirements.txt correct  
- ✔ app runs locally (`python app.py`)  
- ✔ repo opens without errors  

---

## If push fails

Common issue:


fatal: remote origin already exists


Fix:

```bash
git remote remove origin
git remote add origin https://github.com/sadhuram09/SafeNet-AI.git
