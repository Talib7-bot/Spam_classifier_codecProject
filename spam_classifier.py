
# SPAM EMAIL CLASSIFIER

import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
import warnings, os
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from sklearn.pipeline import Pipeline



# 1. LOAD DATASET

print("=" * 55)
print("   SPAM EMAIL CLASSIFIER — Codec Technologies")
print("=" * 55)
print("\n[1] Loading dataset...")

df = pd.read_csv('spam.csv', sep='\t', header=None, names=['label', 'message'], encoding='latin-1')

print(f"    Total samples : {len(df)}")
print(f"    Spam count    : {(df['label']=='spam').sum()}")
print(f"    Ham count     : {(df['label']=='ham').sum()}")



# 2. BASIC IDEA EXPLORATION

print("\n[2] Running Exploratory Data Analysis...")

df['label_num'] = df['label'].map({'ham': 0, 'spam': 1})
df['msg_length'] = df['message'].apply(len)
df['word_count'] = df['message'].apply(lambda x: len(x.split()))



# 3. SPLIT DATA

print("\n[3] Splitting data (80% train / 20% test)...")

X = df['message']
y = df['label_num']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"    Train size : {len(X_train)}")
print(f"    Test size  : {len(X_test)}")



# 4. BUILD PIPELINES

print("\n[4] Building model pipelines (TF-IDF + Classifier)...")

tfidf_params = dict(
    stop_words='english',
    max_features=5000,
    ngram_range=(1, 2)
)

nb_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(**tfidf_params)),
    ('clf',   MultinomialNB(alpha=0.1))
])

svm_pipeline = Pipeline([
    ('tfidf', TfidfVectorizer(**tfidf_params)),
    ('clf',   LinearSVC(C=1.0, max_iter=2000))
])

models = {
    'Naive Bayes': nb_pipeline,
    'SVM (LinearSVC)': svm_pipeline
}



# 5. TRAIN & EVALUATE

print("\n[5] Training and evaluating models...\n")

results = {}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec  = recall_score(y_test, y_pred)
    f1   = f1_score(y_test, y_pred)
    cv   = cross_val_score(model, X, y, cv=5, scoring='f1').mean()

    results[name] = {
        'Accuracy':  acc,
        'Precision': prec,
        'Recall':    rec,
        'F1 Score':  f1,
        'CV F1':     cv,
        'y_pred':    y_pred
    }

    print(f"  ── {name} ──")
    print(f"     Accuracy  : {acc:.4f}  ({acc*100:.2f}%)")
    print(f"     Precision : {prec:.4f}")
    print(f"     Recall    : {rec:.4f}")
    print(f"     F1 Score  : {f1:.4f}")
    print(f"     CV F1(5x) : {cv:.4f}")
    print()
    print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))
    print()



# 6. VISUALIZATIONS

print("[6] Generating visualizations...")

os.makedirs('outputs', exist_ok=True)
plt.rcParams.update({'figure.dpi': 120, 'font.size': 11})
colors = ['#2ECC71', '#E74C3C']


# Fig A: Class Distribution ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('Dataset Overview', fontsize=14, fontweight='bold')

label_counts = df['label'].value_counts()
axes[0].pie(label_counts, labels=['Ham', 'Spam'],
            autopct='%1.1f%%', colors=colors,
            startangle=140, explode=(0, 0.07))
axes[0].set_title('Class Distribution')

sns.histplot(data=df, x='msg_length', hue='label',
             bins=50, kde=True, ax=axes[1],
             palette={'ham': '#2ECC71', 'spam': '#E74C3C'})
axes[1].set_title('Message Length by Class')
axes[1].set_xlabel('Character Count')

plt.tight_layout()
plt.savefig('outputs/01_dataset_overview.png')
plt.show()
plt.close()


# Fig B: Confusion Matrices ---
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
fig.suptitle('Confusion Matrices', fontsize=14, fontweight='bold')

for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res['y_pred'])
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['Ham', 'Spam'],
                yticklabels=['Ham', 'Spam'])
    ax.set_title(name)
    ax.set_xlabel('Predicted')
    ax.set_ylabel('Actual')

plt.tight_layout()
plt.savefig('outputs/02_confusion_matrices.png')
plt.show()
plt.close()



# Fig C: Metric Comparison Bar Chart ---
metrics = ['Accuracy', 'Precision', 'Recall', 'F1 Score', 'CV F1']
nb_vals  = [results['Naive Bayes'][m] for m in metrics]
svm_vals = [results['SVM (LinearSVC)'][m] for m in metrics]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(10, 5))
bars1 = ax.bar(x - width/2, nb_vals,  width, label='Naive Bayes',     color='#3498DB', alpha=0.85)
bars2 = ax.bar(x + width/2, svm_vals, width, label='SVM (LinearSVC)', color='#9B59B6', alpha=0.85)

for bar in bars1 + bars2:
    ax.text(bar.get_x() + bar.get_width()/2,
            bar.get_height() + 0.003,
            f'{bar.get_height():.3f}',
            ha='center', va='bottom', fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.set_ylim(0.85, 1.02)
ax.set_ylabel('Score')
ax.set_title('Naive Bayes vs SVM — Performance Comparison', fontweight='bold')
ax.legend()
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('outputs/03_model_comparison.png')
plt.show()
plt.close()



# 7. LIVE PREDICTION DEMO

print("\n[7] Live Prediction Demo (SVM model):\n")

best_model = svm_pipeline  # SVM wins here

test_emails = [
    "Congratulations! You've won a FREE iPhone. Click here to claim your prize NOW!",
    "Hi, can we reschedule our meeting to 3 PM tomorrow?",
    "URGENT: Your bank account has been compromised. Verify now at http://fakelink.com",
    "The project report is attached. Please review before Monday.",
    "FREE entry in our weekly competition! Text WIN to 87121 to get started!",
]

for email in test_emails:
    pred = best_model.predict([email])[0]
    label = "🚨 SPAM" if pred == 1 else "✅ HAM"
    short = email[:60] + "..." if len(email) > 60 else email
    print(f"  {label}  →  \"{short}\"")

print("\n" + "=" * 55)
print("  All outputs saved to:  outputs/")
print("  Visualizations : 01_dataset_overview.png")
print("                   02_confusion_matrices.png")
print("                   03_model_comparison.png")
print("=" * 55)
