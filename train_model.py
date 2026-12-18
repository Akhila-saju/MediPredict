
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score


# Load datasets
training = pd.read_csv("dataset/Training.csv")
testing = pd.read_csv("dataset/Testing.csv")

# Remove unnecessary column
training = training.drop(columns=["Unnamed: 133"], errors="ignore")
testing = testing.drop(columns=["Unnamed: 133"], errors="ignore")

# Clean disease names
training["prognosis"] = training["prognosis"].str.strip()
testing["prognosis"] = testing["prognosis"].str.strip()

# Combine datasets
data = pd.concat([training, testing], ignore_index=True)

# Remove duplicate records
data = data.drop_duplicates()

print("Total records after removing duplicates:", len(data))

# Separate symptoms and disease labels
X = data.drop(columns=["prognosis"])
y = data["prognosis"]

print("Unique symptom combinations:", len(data))
print("Number of diseases:", y.nunique())

# Split unique records into training and testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Machine learning algorithms
models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        random_state=42
    ),

    "Naive Bayes": GaussianNB()
}

results = {}

# Compare models using cross-validation
for name, model in models.items():

    scores = cross_val_score(
        model,
        X_train,
        y_train,
        cv=4,
        scoring="accuracy"
    )

    results[name] = scores.mean()

    print("\n", name)
    print("Cross-validation accuracy:",
          round(scores.mean() * 100, 2), "%")

# Select the model with the best cross-validation score
best_model_name = max(results, key=results.get)
best_model = models[best_model_name]

# Train selected model
best_model.fit(X_train, y_train)

# Evaluate on unseen test records
predictions = best_model.predict(X_test)

test_accuracy = accuracy_score(y_test, predictions)

print("\nSelected Website Model:", best_model_name)
print("Unseen Test Accuracy:", round(test_accuracy * 100, 2), "%")

# Save model and related information
joblib.dump(best_model, "disease_model.pkl")
joblib.dump(list(X.columns), "symptom_columns.pkl")
joblib.dump(round(test_accuracy * 100, 2), "model_accuracy.pkl")
joblib.dump(best_model_name, "model_name.pkl")

print("\nModel and files saved successfully!")
