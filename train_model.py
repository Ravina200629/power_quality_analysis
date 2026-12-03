import sys
sys.path.insert(0, r"D:\Lib\site-packages")

import os
import json
import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

os.makedirs("model", exist_ok=True)

# 1. Load dataset
df = pd.read_csv("pq_dataset.csv").dropna()
features = ["Voltage_Sag", "Harmonics", "Temperature", "Reactive_Power_Compensation"]
X = df[features]

le = LabelEncoder()
y = le.fit_transform(df["Power_Quality_Issue"])

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 2. Train & Compare 3 Models with Regularization
models = {
    "Random Forest (Proposed)": RandomForestClassifier(
        n_estimators=100, max_depth=3, class_weight="balanced", random_state=42
    ),
    "Decision Tree": DecisionTreeClassifier(
        max_depth=2, class_weight="balanced", random_state=42
    ),
    "Logistic Regression": LogisticRegression(
        class_weight="balanced", random_state=42
    )
}

comparison = []
best_rf = None

for name, clf in models.items():
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    acc = round(accuracy_score(y_test, preds) * 100, 2)
    f1 = round(f1_score(y_test, preds, average="weighted") * 100, 2)
    comparison.append({"model": name, "accuracy": acc, "f1_score": f1})
    if "Random Forest" in name:
        best_rf = clf

# 3. Extract Feature Importances from Random Forest
importances = [round(float(val) * 100, 2) for val in best_rf.feature_importances_]

stats_payload = {
    "comparison": comparison,
    "features": ["Voltage Sag", "Harmonics", "Temperature", "Reactive Power"],
    "importances": importances
}

with open("model/model_stats.json", "w") as f:
    json.dump(stats_payload, f, indent=4)

# 4. Save Model & Encoder
joblib.dump(best_rf, "model/pq_rf_model.pkl")
joblib.dump(le, "model/label_encoder.pkl")

print("Updated Benchmark Metrics:")
for row in comparison:
    print(f" - {row['model']}: Accuracy = {row['accuracy']}%, F1 = {row['f1_score']}%")
print("\nSaved model artifacts & model/model_stats.json successfully!")