import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# 1. Load Data (Review as training, Sentiment as Target)
df = pd.read_csv("IMDB Dataset.csv").sample(5000, random_state=42)
X = df['review']
y = df['sentiment'] # Labels are directly 'positive' or 'negative'

# 2. Split Data (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 3. Convert Text to Numbers (Feature Extraction)
vectorizer = TfidfVectorizer(max_features=5000)
X_train_vec = vectorizer.fit_transform(X_train)
X_test_vec = vectorizer.transform(X_test)

# 4. Model Definition & Training
print("We are using the Logistic Regression model for this project.")
model = LogisticRegression()
model.fit(X_train_vec, y_train)

# 5. Evaluation (Actual vs Predicted)
accuracy = model.score(X_test_vec, y_test)
print(f"Overall Accuracy: {accuracy * 100:.2f}%\n")

print("--- Testing Actual vs Predicted (Sample of 10) ---")
predictions = model.predict(X_test_vec)

# Print Actual vs Predicted for the first 10 test samples
for i in range(10):
    actual_val = y_test.iloc[i]
    pred_val = predictions[i]
    print(f"Review {i+1:<2} | Actual: {actual_val:<8} | Predicted: {pred_val:<8}")