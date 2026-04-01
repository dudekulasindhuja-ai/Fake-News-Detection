import os
import pickle
from sklearn.datasets import load_files
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, accuracy_score

from utils import clean_text


# -------------------------------
# 1️⃣ Load Dataset
# -------------------------------
print("Loading dataset...")
data = load_files("dataset", encoding="utf-8")

X = data.data
y = data.target

print("Total raw samples:", len(X))
print("Class distribution:", {i: list(y).count(i) for i in set(y)})


# -------------------------------
# 2️⃣ Clean Text
# -------------------------------
print("Cleaning text...")
X = [clean_text(text) for text in X]

# Optional diagnostic
lengths = [len(text.split()) for text in X]
print("Average words per article:", sum(lengths) / len(lengths))


# -------------------------------
# 3️⃣ TF-IDF Vectorization
# -------------------------------
print("Vectorizing text...")
vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words="english",
    ngram_range=(1, 2)  # unigrams + bigrams
)

X = vectorizer.fit_transform(X)

print("Number of features:", X.shape[1])


# -------------------------------
# 4️⃣ Train-Test Split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -------------------------------
# 5️⃣ Train Model
# -------------------------------
print("Training model...")
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)


# -------------------------------
# 6️⃣ Evaluation
# -------------------------------
print("Evaluating model...")
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
print("\nAccuracy:", accuracy)
print("\nClassification Report:\n")
print(classification_report(y_test, y_pred))


# -------------------------------
# 7️⃣ Save Model
# -------------------------------
print("Saving model...")

os.makedirs("models", exist_ok=True)

pickle.dump(model, open("models/model.pkl", "wb"))
pickle.dump(vectorizer, open("models/vectorizer.pkl", "wb"))

print("Model and vectorizer saved successfully.")