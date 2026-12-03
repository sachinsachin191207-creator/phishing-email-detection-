# Phishing Email Detection Model

A beginner-friendly machine-learning project that classifies email text as **Phishing (1)** or **Safe (0)** using `CountVectorizer` and `MultinomialNB`.

## Features

- CSV dataset with labelled example emails
- Text-to-number conversion with CountVectorizer
- Train/test split with stratification
- Multinomial Naive Bayes classifier
- Accuracy, precision, recall, F1-score and confusion matrix
- Flask web page for testing new email text
- Basic unit tests

## Project structure

```text
phishing_email_detection/
├── app.py
├── classifier.py
├── train_model.py
├── requirements.txt
├── README.md
├── data/
│   └── email_dataset.csv
├── models/                 # created after training
├── templates/
│   └── index.html
├── static/
│   └── style.css
└── tests/
    └── test_classifier.py
```

## Setup (Windows PowerShell)

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Train the model

```powershell
python train_model.py
```

This creates `models/phishing_model.joblib` and `models/metrics.json`.

## Run the web application

```powershell
python app.py
```

Open http://127.0.0.1:5000 in your browser, paste an email, and click **Analyze email**.

## Run tests

```powershell
pytest -q
```

## Dataset and limitations

`data/email_dataset.csv` contains a small, hand-authored demonstration dataset for learning and checking the full workflow. It is **not** a representative production dataset. Accuracy on this dataset must not be presented as real-world phishing detection performance. For a serious evaluation, replace it with a larger, properly sourced and licensed dataset, remove duplicates, check class balance, and use a separate untouched test set.

The model uses email text only. It does not inspect sender authentication, headers, attachments, domain reputation, redirects, or the actual safety of URLs. A high confidence score is not proof that a message is safe or malicious.

## Labels

- `0` = Safe / legitimate email
- `1` = Phishing email

## Technology

Python · Pandas · Scikit-learn · Flask · Joblib · Pytest
