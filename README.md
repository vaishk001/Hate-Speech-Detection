# Hate Speech Detection

A multilingual text and image classification project exploring machine learning, natural language processing (NLP), transformer models and optical character recognition (OCR) to support human content moderation.

**[🌐 Live Demo](https://hate-speech-detector-nfjf.onrender.com)** · **[Project Overview](./PROJECT_OVERVIEW.md)**

> The demo is hosted on Render and may take a moment to wake up after inactivity.

## What it does

- Classifies English, Hindi and Hinglish text as normal, offensive or hateful.
- Compares traditional machine-learning models and transformer-based classifiers.
- Extracts text from images and screenshots using EasyOCR.
- Explores context-aware moderation recommendations and toxicity redaction.

## Tech stack

Python · NiceGUI · NumPy · Pandas · Scikit-learn · PyTorch · Transformers · EasyOCR · SQLite

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python app.py
```

See the [project overview](./PROJECT_OVERVIEW.md) for model setup, dataset preparation and database initialization.

## Responsible use

This is a learning-focused moderation assistant, not an automatic decision-maker. Predictions can be inaccurate or biased, especially for nuanced context and underrepresented language varieties. Keep humans involved in moderation decisions.
