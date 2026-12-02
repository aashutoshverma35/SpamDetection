# Spam / Ham SMS Classifier & Web App

An end-to-end Machine Learning NLP project that classifies SMS and short text messages as **Spam** or **Ham (Legitimate)**, complete with model benchmarking and an interactive Streamlit web dashboard.

---

## 🌟 Key Improvements & Features
- **Model Comparison Suite**: Automatically benchmarks **Multinomial Naive Bayes**, **Logistic Regression (Class-Balanced)**, and **Linear Support Vector Machine (LinearSVC)** using 5-Fold Stratified Cross-Validation.
- **Leak-Free End-to-End Pipeline**: Text cleaning and regex normalization (`url`, `num`) are encapsulated inside a custom scikit-learn `TextCleaner` transformer within the serialized pipeline, preventing training-serving skew.
- **Interactive Web App**: Includes a modern **Streamlit** dashboard (`app.py`) supporting:
  - Real-time single message classification with confidence breakdown and risk gauges.
  - Preset test templates (lottery scam, bank alert, casual chat).
  - Bulk CSV batch upload and annotation with downloadable CSV export.
- **Enhanced CLI**: Single command testing (`python spam_classifier.py --predict "..."`).

---

## 📊 Benchmark Results

Evaluated on the Kaggle SMS Spam Collection dataset (5,171 deduplicated messages, 87.4% Ham / 12.6% Spam):

### 5-Fold Stratified Cross-Validation (Training Set)
| Model | Mean F1 | Precision | Recall |
|---|---|---|---|
| **Multinomial Naive Bayes** (Best) | **0.9420** | **0.9774** | 0.9099 |
| **LinearSVC (Calibrated)** | 0.9280 | 0.9069 | **0.9501** |
| **Logistic Regression (Balanced)** | 0.8671 | 0.7997 | 0.9482 |

### Final Holdout Test Set (20% split)
| Metric | Score |
|---|---|
| **Accuracy** | **98.84%** |
| **Precision** | **97.60%** (Crucial: minimizes false spam flags) |
| **Recall** | **93.13%** |
| **F1-Score** | **95.31%** |
| **ROC-AUC** | **0.9923** |

---

## 🚀 Getting Started

### 1. Setup Environment
```bash
# Create and activate virtual environment
python -m venv venv
venv\Scripts\activate       # Windows (Mac/Linux: source venv/bin/activate)

# Install dependencies
pip install -r requirements.txt
```

### 2. Train & Benchmark Models
To run cross-validation, train the best pipeline, and generate the confusion matrix:
```bash
python spam_classifier.py
```
To train a specific model candidate:
```bash
python spam_classifier.py --model LinearSVC
```

### 3. CLI Prediction
```bash
python spam_classifier.py --predict "URGENT: Click http://bit.ly/claim to win $1000 cash!"
```

### 4. Launch Interactive Web Dashboard
```bash
streamlit run app.py
```

---

## 📁 Project Structure
```text
├── app.py                 # Streamlit web application
├── spam_classifier.py     # Training, cross-validation & CLI inference pipeline
├── spam.csv               # Dataset (Kaggle SMS Spam Collection)
├── spam_model.joblib      # Serialized trained scikit-learn pipeline
├── requirements.txt       # Dependencies
├── screenshots/
│   └── confusion_matrix.png # Generated confusion matrix plot
└── README.md
```
