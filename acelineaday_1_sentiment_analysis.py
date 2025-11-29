# SENTIMENT ANALYSIS 

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# --- STEP 1: Create a small dataset ---
data = {
    "text": [
        "I love this product", "This is amazing", "Fantastic experience",
        "Great quality", "Really enjoyed it", "This is good", "Absolutely wonderful",
        "I hate this", "This is terrible", "Worst thing ever",
        "Not good at all", "Really bad", "I disliked this", "Awful service",
        "I enjoyed this very much", "Super positive experience",
        "Bad experience", "I am not happy", "I am very happy",
        "Terrible product", "Amazing results", "Horrible results",
        "Excellent choice", "Poor performance", "Lovely design",
        "Disgusting", "Not satisfied", "Very satisfied",
        "The best thing ever", "The worst thing ever"
    ],
    "sentiment": [
        "positive","positive","positive",
        "positive","positive","positive","positive",
        "negative","negative","negative",
        "negative","negative","negative","negative",
        "positive","positive",
        "negative","negative","positive",
        "negative","positive","negative",
        "positive","negative","positive",
        "negative","negative","positive",
        "positive","negative"
    ]
}


df = pd.DataFrame(data)

# --- STEP 2: Extract X & y ---
X = df["text"]
y = df["sentiment"]

# Convert labels to 0/1
y = y.map({"negative": 0, "positive": 1})

# --- STEP 3: Vectorization ---
vectorizer = CountVectorizer()
X_vectors = vectorizer.fit_transform(X)

# --- STEP 4: Split data ---
X_train, X_test, y_train, y_test = train_test_split(
    X_vectors, y, test_size=0.2, random_state=42
)

# --- STEP 5: Train model ---
model = LogisticRegression()
model.fit(X_train, y_train)

# --- STEP 6: Evaluate ---
preds = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, preds))
print(classification_report(y_test, preds))

# --- STEP 7: Test sample sentences ---
sample = ["I really enjoyed this", "This is the worst"]
sample_vec = vectorizer.transform(sample)

print("Predictions:", model.predict(sample_vec))
