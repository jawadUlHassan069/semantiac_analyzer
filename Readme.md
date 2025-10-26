# 🧠 Semantic Text Analyzer (Django + NLP + Gemini)

This project is a **Django-based text analysis web app** that combines **spaCy**, **Sentence Transformers**, and **Google Gemini** to perform powerful Natural Language Processing (NLP) tasks such as:

- Named Entity Recognition (NER)
- Sentence similarity & embeddings
- Semantic search across documents
- Automated text summarization

---

## 🚀 Features

✅ Analyze text for:
- Tokens, parts of speech, and dependencies  
- Named entities (people, orgs, locations, etc.)  
- Lemmas and grammatical structure  

✅ Perform:
- **Semantic similarity** between queries and a text corpus  
- **Automatic summaries** generated via **Google Gemini API**

---

## 🛠️ Tech Stack

| Layer | Technology |
|-------|-------------|
| **Framework** | Django 5.x |
| **NLP** | spaCy (`en_core_web_sm` model) |
| **Embeddings** | SentenceTransformers (`all-MiniLM-L6-v2`) |
| **LLM Summaries** | Google Gemini API |
| **Language** | Python 3.10+ |

---

## 📦 Installation Guide

### 1️⃣ Clone the repository
```bash
git clone https://github.com/jawadUlHassan069/semantic-analyzer-django.git
cd semantic-analyzer-django

##Create Virtual Environment:

python -m venv venv
venv\Scripts\activate.ps1      # Windows
source venv/bin/activate   # macOS/Linux

##Install Dependencies:
pip install -r requirements.txt


#Download Spacy Model for Linguistic Analysis
python -m spacy download en_core_web_sm

#SetUp Environment Variable
GOOGLE_API_KEY=your_api_key_here

#Run Django Server
python manage.py migrate
python manage.py runserver


