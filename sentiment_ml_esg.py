import requests
from bs4 import BeautifulSoup
import pandas as pd
from transformers import pipeline
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
from selenium import webdriver
from selenium.webdriver.common.by import By

# ✅ Step 1: Scrape ESG headlines using Selenium
driver = webdriver.Chrome()
driver.get("https://www.reuters.com/sustainability/")
elements = driver.find_elements(By.TAG_NAME, "h3")
headlines = [e.text for e in elements if e.text.strip()]
driver.quit()

# If scraping fails, use fallback
if len(headlines) == 0:
    headlines = [
        "Microsoft invests in renewable energy to meet ESG goals",
        "Climate change poses risks to global supply chains",
        "Tesla reports record EV sales driven by sustainability demand",
        "Oil companies face pressure from investors on ESG practices",
        "Governments push stricter ESG reporting standards for corporations",
        "Major banks commit to financing green energy projects",
        "Tech giants set ambitious carbon neutrality targets",
        "New ESG regulations reshape corporate reporting landscape"
    ]


df = pd.DataFrame(headlines, columns=["Headline"])


# Step 2: Generate labels using Hugging Face
sentiment_analyzer = pipeline("sentiment-analysis")
df["Label"] = df["Headline"].apply(lambda x: sentiment_analyzer(x)[0]["label"])

print("Sample Labeled Data:\n", df.head())

# Step 3: Split into train/test
X_train, X_test, y_train, y_test = train_test_split(df["Headline"], df["Label"], test_size=0.2, random_state=42)

# Step 4: TF-IDF Vectorization
vectorizer = TfidfVectorizer(stop_words="english", max_features=3000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# Step 5: Train Logistic Regression
model = LogisticRegression(max_iter=1000)
model.fit(X_train_vec, y_train)

# Step 6: Predictions
y_pred = model.predict(X_test_vec)

# Step 7: Evaluation
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=model.classes_, yticklabels=model.classes_)
plt.title("Confusion Matrix - Logistic Regression on ESG Headlines")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()