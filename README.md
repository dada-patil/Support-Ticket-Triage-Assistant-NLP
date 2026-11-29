# 🎫 TicketIQ – Support Ticket Triage Assistant (NLP Project)

Reads a customer support message and predicts:
1. **Category** – Billing, Technical, Account, Delivery, General
2. **Priority** – High, Medium, Low
3. **Routing + SLA** – which team handles it and how fast
4. **Explanation** – the words that influenced each prediction

## Project structure
| File | Purpose |
|---|---|
| `generate_dataset.py` | Builds demo dataset `tickets.csv` (2,500 tickets) |
| `train_model.py` | Cleans text, TF-IDF, trains 2 Logistic Regression models, evaluates, saves `.pkl` files |
| `app.py` | Streamlit web app |
| `requirements.txt` | Dependencies |

## How to run
```bash
pip install -r requirements.txt
python generate_dataset.py     # creates tickets.csv
python train_model.py          # trains and saves models
streamlit run app.py
```

## NLP pipeline
1. Lowercase → remove URLs → remove punctuation → remove digits → normalise spaces
2. TF-IDF with unigrams + bigrams (max 8,000 features, sublinear TF)
3. Two Logistic Regression classifiers (category, priority)
4. Explainability: `coefficient × TF-IDF value` per word for the predicted class

## Important note on results
`tickets.csv` is **synthetic** (template-based), so category accuracy is ~100% –
real tickets are messier. To make the project stronger, replace `tickets.csv`
with a real dataset (e.g. Kaggle "Customer Support Tickets") that has columns
`message, category, priority`, then re-run `train_model.py`. Everything else works unchanged.

## Viva / report talking points
- Why TF-IDF over Bag-of-Words? Down-weights common words, highlights discriminative ones.
- Why Logistic Regression? Fast, strong on sparse text, and its coefficients make it explainable.
- Why two models? Category (topic) and priority (tone/urgency) depend on different words.
- Metrics: accuracy, precision, recall, F1, confusion matrix.

## Future improvements
- Add sentiment/anger detection; try LinearSVC, Random Forest, or DistilBERT and compare
- Stopword removal / lemmatization (NLTK or spaCy) and hyperparameter tuning (GridSearchCV)
- Multilingual tickets, auto-reply drafting, database storage of tickets
- Deploy on Streamlit Community Cloud
