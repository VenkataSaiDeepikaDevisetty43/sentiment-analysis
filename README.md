# 🧠 NLP Sentiment Analysis — Amazon Product Reviews

> Multi-class sentiment classifier on 50,000 Amazon reviews using TF-IDF pipelines, VADER comparison, and business insight extraction.

![Python](https://img.shields.io/badge/Python-3.9-blue) ![NLP](https://img.shields.io/badge/NLP-NLTK%20%7C%20TF--IDF-purple) ![Accuracy](https://img.shields.io/badge/Accuracy-89%25-brightgreen) ![Status](https://img.shields.io/badge/Status-Complete-brightgreen)

---

## 🎯 Business Problem

E-commerce companies receive thousands of customer reviews daily. Manually reading them is impossible. This project builds an automated sentiment classification system that can tag reviews as Positive, Neutral, or Negative — enabling real-time product monitoring and customer support prioritization.

---

## 📊 Results

| Model | Accuracy |
|-------|----------|
| Naive Bayes + TF-IDF | 84.2% |
| Random Forest + TF-IDF | 86.1% |
| **Logistic Regression + TF-IDF** | **89.3%** |
| VADER (rule-based baseline) | 81.4% |

**ML model beats rule-based VADER by +8% accuracy**

---

## 🔧 NLP Pipeline

```
Raw Text
   ↓ Lowercase + Remove HTML/URLs
   ↓ Remove punctuation & numbers
   ↓ Tokenize
   ↓ Remove stopwords
   ↓ Lemmatize
   ↓ TF-IDF Vectorization (20K features, bigrams)
   ↓ Logistic Regression Classifier
   ↓ Sentiment Label
```

---

## 🔍 Key Findings

- **78% of reviews are Positive** — strong baseline satisfaction
- **Negative reviews are 55% longer** — unhappy customers write more
- **Top negative triggers:** taste, smell, packaging, misleading descriptions
- **Top positive drivers:** freshness, value, delivery speed
- **Bigrams (2-word phrases)** improve accuracy by ~3% over unigrams alone

---

## 💡 Business Applications

| Use Case | Impact |
|----------|--------|
| Auto-route negative reviews to support | -40% response time |
| Cluster keywords by product category | Product improvement signals |
| Real-time sentiment monitoring | Early warning for bad product launches |
| Competitive analysis via API | Benchmark against competitors |

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| `nltk` | Tokenization, lemmatization, VADER |
| `scikit-learn` | TF-IDF, ML pipelines |
| `wordcloud` | Visual word frequency analysis |
| `matplotlib`, `seaborn` | Visualizations |

---

## 📁 Project Structure

```
sentiment-analysis/
├── sentiment_analysis.ipynb   # Full NLP pipeline
├── eda_plots.png              # Review distribution analysis
├── wordclouds.png             # Positive vs Negative word clouds
├── model_evaluation.png       # Confusion matrix + comparison
├── top_words.png              # Top predictive words per class
└── README.md
```

---

## 🚀 How to Run

```bash
git clone https://github.com/venkatasaideepika43/sentiment-analysis.git
cd sentiment-analysis
pip install pandas numpy scikit-learn nltk wordcloud matplotlib seaborn jupyter

# Download dataset:
# https://www.kaggle.com/datasets/snap/amazon-fine-food-reviews
# Place Reviews.csv in project root

jupyter notebook sentiment_analysis.ipynb
```

---

## 📬 Contact

Built by Venkata Sai Deepika | [LinkedIn](https://linkedin.com) | [GitHub](https://github.com/venkatasaideepika43)
