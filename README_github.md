## 📧 Spam Email Classifier

A machine learning project that detects and filters **spam emails** using Natural Language Processing (NLP). Two classification models are trained and compared — **Naive Bayes** and **Support Vector Machine (SVM)**.

Built as part of the **Codec Technologies AI Internship**.

---

# 📌 About the Project

Spam detection is one of the most common real-world applications of machine learning. This project takes raw email/SMS text as input, converts it into numerical features using **TF-IDF**, and classifies it as either **Spam** or **Ham (Not Spam)**.

---

# 📂 Project Structure

```
Spam Classifier/
│
├── spam_classifier_1.py      # Main Python script
├── spam.csv                  # Dataset (UCI SMS Spam Collection)
├── README.md                 # Project documentation
└── outputs/
    ├── 01_dataset_overview.png     # Class distribution + message length
    ├── 02_confusion_matrices.png   # NB vs SVM confusion matrices
    └── 03_model_comparison.png     # Metric comparison bar chart
```

---

# 📊 Dataset

- **Name:** UCI SMS Spam Collection Dataset
- **Source:** https://archive.ics.uci.edu/dataset/228/sms+spam+collection
- **Total Messages:** 5,572
- **Spam:** 747 messages (13.4%)
- **Ham:** 4,825 messages (86.6%)
- **Format:** Two columns — `label` (spam/ham) and `message` (text)

---

# ⚙️ How It Works

## Pipeline
```
Raw Text  →  TF-IDF Vectorizer  →  Classifier  →  Spam / Ham
```

### Steps
1. **Load Dataset** — reads `spam.csv` locally
2. **Basic Data Exploration** — checks class counts, message length, word count
3. **Split Data** — 80% training, 20% testing (stratified)
4. **Build Pipelines** — TF-IDF + Naive Bayes and TF-IDF + SVM
5. **Train & Evaluate** — accuracy, precision, recall, F1, 5-fold cross validation
6. **Visualizations** — 3 charts saved to `outputs/` folder
7. **Live Prediction Demo** — tests 5 real-world sample emails

---

# 🤖 Models Used

## Naive Bayes (`MultinomialNB`)
- Works on **word probability** — learns how likely each word is to appear in spam vs ham
- Fast and simple
- Uses Laplace smoothing (`alpha=0.1`) to handle unseen words

## SVM — Support Vector Machine (`LinearSVC`)
- Finds the best **decision boundary** separating spam and ham in TF-IDF space
- Higher precision — fewer false positives (normal emails wrongly flagged as spam)

## TF-IDF Vectorizer (Feature Extraction)
- Converts raw text into numbers
- Words like "FREE", "WIN", "URGENT" that appear often in spam get high scores
- Uses **bigrams** (two-word phrases like "click here", "free prize") for better accuracy
- Top 5000 features, English stop words removed

---

# 📈 Results

| Model | Accuracy | Precision | Recall | F1 Score | CV F1 (5-fold) |
|---|---|---|---|---|---|
| Naive Bayes | **98.39%** | 97.81% | 89.93% | 93.71% | 94.16% |
| SVM (LinearSVC) | 98.30% | 98.51% | 88.59% | 93.29% | 93.50% |

- **Naive Bayes** has higher recall — catches more spam
- **SVM** has higher precision — fewer false alarms
- Both models show no overfitting (CV scores match test scores)

---

# 🔍 Live Prediction Demo

```
🚨 SPAM  →  "Congratulations! You've won a FREE iPhone. Click here to claim..."
✅ HAM   →  "Hi, can we reschedule our meeting to 3 PM tomorrow?"
🚨 SPAM  →  "URGENT: Your bank account has been compromised. Verify now..."
✅ HAM   →  "The project report is attached. Please review before Monday."
```

---

# 🛠 Tech Stack

| Tool | Purpose |
|---|---|
| Python 3.x | Programming language |
| pandas, numpy | Data handling |
| scikit-learn | TF-IDF, Naive Bayes, SVM, metrics |
| matplotlib, seaborn | Visualizations |

---

# ▶️ How to Run

**1. Clone the repository**
```bash
git clone https://github.com/your-username/spam-classifier.git
cd spam-classifier
```

**2. Install dependencies**
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

**3. Run the script**
```bash
python spam_classifier_1.py
```

Output charts will be saved inside the `outputs/` folder automatically.

---

# 📉 Visualizations

| Chart | Description |
|---|---|
| `01_dataset_overview.png` | Pie chart (spam vs ham) + message length histogram |
| `02_confusion_matrices.png` | True/false positives for both models |
| `03_model_comparison.png` | Side-by-side bar chart of all 5 metrics |

---

*Internship Project — Codec Technologies | Artificial Intelligence Domain*
