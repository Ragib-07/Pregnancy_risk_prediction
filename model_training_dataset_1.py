import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report

from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression


# Load dataset
df = pd.read_csv("dataset_1.csv")


# Remove rows where target value is missing
df = df.dropna(subset=["Risk_Level"])


# Separate input and output
X = df.drop("Risk_Level", axis=1)
y = df["Risk_Level"].astype(int)


# Select numeric columns
numeric_columns = X.select_dtypes(include=["int64", "float64"]).columns


# Train-test split
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Train-validation split for choosing best model
X_train, X_valid, y_train, y_valid = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.2,
    random_state=42,
    stratify=y_train_full
)


def create_pipeline(model):
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="mean")),
        ("scaler", StandardScaler())
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, numeric_columns)
    ])

    pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipeline


# Internal model and hyperparameter experiments
experiments = [
    ("Random Forest", RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)),
    ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)),
    ("Random Forest", RandomForestClassifier(n_estimators=50, max_depth=None, random_state=42)),
    ("Random Forest", RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)),

    ("Decision Tree", DecisionTreeClassifier(max_depth=3, random_state=42)),
    ("Decision Tree", DecisionTreeClassifier(max_depth=5, random_state=42)),
    ("Decision Tree", DecisionTreeClassifier(max_depth=None, random_state=42)),

    ("Logistic Regression", LogisticRegression(C=0.1, max_iter=1000, solver="liblinear")),
    ("Logistic Regression", LogisticRegression(C=1, max_iter=1000, solver="liblinear")),
    ("Logistic Regression", LogisticRegression(C=10, max_iter=1000, solver="liblinear"))
]


best_score = 0
best_name = ""
best_model_object = None


# Try every model and keep the best one
for model_name, model_object in experiments:
    pipeline = create_pipeline(model_object)
    pipeline.fit(X_train, y_train)

    valid_predictions = pipeline.predict(X_valid)
    valid_accuracy = accuracy_score(y_valid, valid_predictions)

    print(model_name, "accuracy:", valid_accuracy)

    if valid_accuracy > best_score:
        best_score = valid_accuracy
        best_name = model_name
        best_model_object = model_object


# Train final best model again on full training data
best_model = create_pipeline(best_model_object)
best_model.fit(X_train_full, y_train_full)


# Test final model
test_predictions = best_model.predict(X_test)
test_accuracy = accuracy_score(y_test, test_predictions)

print("\n==============================")
print("Best model for dataset 1:", best_name)
print("Best validation accuracy:", best_score)
print("Final test accuracy:", test_accuracy)
print("\nClassification report:")
print(classification_report(y_test, test_predictions))


# Save best model
joblib.dump(best_model, "best_model_dataset_1.pkl", compress=3)

print("\nModel saved successfully as best_model_dataset_1.pkl")

