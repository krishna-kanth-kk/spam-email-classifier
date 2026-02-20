"""
Spam Email Classifier using Naive Bayes + NLP
==============================================
Uses the SMS Spam Collection dataset (also works as email classifier).
Achieves ~98% accuracy using TF-IDF + Multinomial Naive Bayes.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os
import urllib.request
import zipfile

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)
import joblib

# ─── 1. DOWNLOAD DATASET ──────────────────────────────────────────────────────

DATA_URL  = "https://archive.ics.uci.edu/ml/machine-learning-databases/00228/smsspamcollection.zip"
DATA_DIR  = "data"
DATA_FILE = os.path.join(DATA_DIR, "SMSSpamCollection")

os.makedirs(DATA_DIR, exist_ok=True)
os.makedirs("plots", exist_ok=True)
os.makedirs("saved_model", exist_ok=True)

if not os.path.exists(DATA_FILE):
    print("Downloading SMS Spam Collection dataset...")
    zip_path = os.path.join(DATA_DIR, "smsspamcollection.zip")
    urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path, 'r') as z:
        z.extractall(DATA_DIR)
    print("✅ Dataset downloaded and extracted.")
else:
    print("Dataset already exists, skipping download.")

# ─── 2. LOAD & EXPLORE DATA ───────────────────────────────────────────────────

df = pd.read_csv(DATA_FILE, sep='\t', header=None, names=['label', 'message'])
print(f"\nDataset shape: {df.shape}")
print(df['label'].value_counts())
print("\nSample rows:")
print(df.sample(5, random_state=42))

# Encode labels: ham=0, spam=1
df['label_enc'] = df['label'].map({'ham': 0, 'spam': 1})

# Add useful text features
df['msg_length']    = df['message'].apply(len)
df['word_count']    = df['message'].apply(lambda x: len(x.split()))
df['exclamation']   = df['message'].apply(lambda x: x.count('!'))
df['capitalized']   = df['message'].apply(lambda x: sum(1 for w in x.split() if w.isupper()))

# ─── 3. VISUALISATIONS ────────────────────────────────────────────────────────

fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle("Spam vs Ham — Exploratory Data Analysis", fontsize=14, fontweight='bold')

# 3a. Label distribution
df['label'].value_counts().plot(
    kind='bar', ax=axes[0, 0],
    color=['steelblue', 'tomato'], edgecolor='black'
)
axes[0, 0].set_title("Label Distribution")
axes[0, 0].set_ylabel("Count")
axes[0, 0].set_xticklabels(['Ham', 'Spam'], rotation=0)
for bar in axes[0, 0].patches:
    axes[0, 0].text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + 20,
                    f'{int(bar.get_height())}', ha='center', fontsize=10)

# 3b. Message length by label
df[df['label']=='ham']['msg_length'].plot(
    kind='hist', bins=50, alpha=0.6, label='Ham', ax=axes[0, 1], color='steelblue')
df[df['label']=='spam']['msg_length'].plot(
    kind='hist', bins=50, alpha=0.6, label='Spam', ax=axes[0, 1], color='tomato')
axes[0, 1].set_title("Message Length Distribution")
axes[0, 1].set_xlabel("Characters")
axes[0, 1].legend()

# 3c. Word count distribution
df[df['label']=='ham']['word_count'].plot(
    kind='hist', bins=40, alpha=0.6, label='Ham', ax=axes[1, 0], color='steelblue')
df[df['label']=='spam']['word_count'].plot(
    kind='hist', bins=40, alpha=0.6, label='Spam', ax=axes[1, 0], color='tomato')
axes[1, 0].set_title("Word Count Distribution")
axes[1, 0].set_xlabel("Words")
axes[1, 0].legend()

# 3d. Exclamation marks
avg_excl = df.groupby('label')['exclamation'].mean()
avg_excl.plot(kind='bar', ax=axes[1, 1], color=['steelblue', 'tomato'], edgecolor='black')
axes[1, 1].set_title("Avg. Exclamation Marks per Message")
axes[1, 1].set_xticklabels(['Ham', 'Spam'], rotation=0)

plt.tight_layout()
plt.savefig("plots/eda.png", dpi=150)
print("\n📊 EDA plot saved → plots/eda.png")

# ─── 4. TRAIN / TEST SPLIT ────────────────────────────────────────────────────

X = df['message']
y = df['label_enc']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"\nTrain size : {len(X_train)}")
print(f"Test size  : {len(X_test)}")

# ─── 5. BUILD PIPELINE ────────────────────────────────────────────────────────

pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(
        stop_words='english',
        ngram_range=(1, 2),      # unigrams + bigrams
        max_features=10_000,
        min_df=2,
        sublinear_tf=True
    )),
    ('clf', MultinomialNB(alpha=0.1))
])

# ─── 6. TRAIN ─────────────────────────────────────────────────────────────────

print("\nTraining Naive Bayes pipeline...")
pipeline.fit(X_train, y_train)
print("Training complete!")

# ─── 7. EVALUATE ──────────────────────────────────────────────────────────────

y_pred = pipeline.predict(X_test)

acc  = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec  = recall_score(y_test, y_pred)
f1   = f1_score(y_test, y_pred)

print("\n" + "="*45)
print("           MODEL EVALUATION RESULTS")
print("="*45)
print(f"  Accuracy  : {acc * 100:.2f}%")
print(f"  Precision : {prec * 100:.2f}%")
print(f"  Recall    : {rec  * 100:.2f}%")
print(f"  F1 Score  : {f1   * 100:.2f}%")
print("="*45)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

# ─── 8. CONFUSION MATRIX ──────────────────────────────────────────────────────

cm = confusion_matrix(y_test, y_pred)

fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Ham', 'Spam'],
            yticklabels=['Ham', 'Spam'],
            linewidths=0.5, ax=ax)
ax.set_xlabel("Predicted Label", fontsize=12)
ax.set_ylabel("True Label",      fontsize=12)
ax.set_title(f"Confusion Matrix  (Accuracy: {acc*100:.1f}%)", fontsize=13)
plt.tight_layout()
plt.savefig("plots/confusion_matrix.png", dpi=150)
print("📊 Confusion matrix saved → plots/confusion_matrix.png")
plt.show()

# ─── 9. TOP SPAM/HAM FEATURES ─────────────────────────────────────────────────

vectorizer = pipeline.named_steps['tfidf']
clf        = pipeline.named_steps['clf']

feature_names  = np.array(vectorizer.get_feature_names_out())
log_probs_spam = clf.feature_log_prob_[1]
log_probs_ham  = clf.feature_log_prob_[0]

top_spam = feature_names[np.argsort(log_probs_spam)[-20:][::-1]]
top_ham  = feature_names[np.argsort(log_probs_ham )[-20:][::-1]]

print("\n🔴 Top 20 SPAM indicators :", ", ".join(top_spam))
print("🟢 Top 20 HAM  indicators :", ", ".join(top_ham))

# Bar chart of top features
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

spam_scores = log_probs_spam[np.argsort(log_probs_spam)[-15:][::-1]]
ham_scores  = log_probs_ham[np.argsort(log_probs_ham )[-15:][::-1]]

ax1.barh(top_spam[:15][::-1], spam_scores[:15][::-1], color='tomato', edgecolor='black')
ax1.set_title("Top 15 SPAM Indicator Words")
ax1.set_xlabel("Log Probability")

ax2.barh(top_ham[:15][::-1], ham_scores[:15][::-1], color='steelblue', edgecolor='black')
ax2.set_title("Top 15 HAM Indicator Words")
ax2.set_xlabel("Log Probability")

plt.tight_layout()
plt.savefig("plots/top_features.png", dpi=150)
print("📊 Feature importance plot saved → plots/top_features.png")

# ─── 10. SAVE MODEL ───────────────────────────────────────────────────────────

joblib.dump(pipeline, "saved_model/spam_classifier.pkl")
print("\n💾 Model saved → saved_model/spam_classifier.pkl")