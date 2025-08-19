import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

# Step 1: Load dataset (IMDB movie reviews dataset from sklearn for demo)
# You can replace this with any ESG-related dataset later
from sklearn.datasets import fetch_20newsgroups

categories = ['sci.space', 'talk.politics.misc']  # just two categories for simplicity
data = fetch_20newsgroups(subset='train', categories=categories, shuffle=True, random_state=42)

df = pd.DataFrame({"text": data.data, "target": data.target})
df["label"] = df["target"].map({0: "Negative", 1: "Positive"})  # map to sentiment labels

print("Sample Data:\n", df.head())

# Step 2: Split dataset
X_train, X_test, y_train, y_test = train_test_split(df["text"], df["label"], test_size=0.2, random_state=42)

# Step 3: Vectorize text with TF-IDF
vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step 4: Train Logistic Regression Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# Step 5: Predictions
y_pred = model.predict(X_test_vec)

# Step 6: Evaluation
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix Visualization
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=model.classes_, yticklabels=model.classes_)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()
