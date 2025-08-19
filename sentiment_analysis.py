from selenium import webdriver
from selenium.webdriver.common.by import By
import pandas as pd
from transformers import pipeline
import matplotlib.pyplot as plt
import seaborn as sns

# ✅ Step 1: Scrape ESG news headlines using Selenium
driver = webdriver.Chrome()
driver.get("https://www.reuters.com/sustainability/")
elements = driver.find_elements(By.TAG_NAME, "h3")
headlines = [e.text for e in elements if e.text.strip()]
driver.quit()

# If scraping fails (no headlines found), fallback headlines
if not headlines:
    headlines = [
        "Microsoft invests in renewable energy to meet ESG goals",
        "Climate change poses risks to global supply chains",
        "Tesla reports record EV sales driven by sustainability demand",
        "Oil companies face pressure from investors on ESG practices",
        "Governments push stricter ESG reporting standards for corporations"
    ]

df = pd.DataFrame(headlines, columns=["Headline"])
print("Sample Headlines:\n", df.head())

# Step 2: Load Hugging Face Sentiment Model
sentiment_analyzer = pipeline("sentiment-analysis")

# Step 3: Apply Sentiment Analysis
df["Sentiment"] = df["Headline"].apply(lambda x: sentiment_analyzer(x)[0]["label"])
df["Confidence"] = df["Headline"].apply(lambda x: sentiment_analyzer(x)[0]["score"])

print("\nHeadlines with Sentiment:\n", df)

# Step 4: Visualization
plt.figure(figsize=(6,4))
sns.countplot(x="Sentiment", hue="Sentiment", data=df, palette="viridis", legend=False)
plt.title("Sentiment Distribution of ESG News Headlines")
plt.xlabel("Sentiment")
plt.ylabel("Count")
plt.show()

# Step 5: Save Results to CSV
df.to_csv("esg_sentiment_results.csv", index=False)
print("\nResults saved to 'esg_sentiment_results.csv'")