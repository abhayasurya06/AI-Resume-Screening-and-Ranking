
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models"
REPORT_DIR = ROOT / "reports"

for folder in [DATA_DIR, MODEL_DIR, REPORT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# -------------------------------------------------
# 1. Generate reproducible synthetic resume-JD data
# -------------------------------------------------

def generate_dataset(n=2000, random_state=42):

    rng = np.random.default_rng(random_state)

    rows = []

    for _ in range(n):

        skill_ratio = rng.uniform(0, 1)

        experience_known = rng.choice([0, 1], p=[0.15, 0.85])
        education_known = rng.choice([0, 1], p=[0.10, 0.90])

        experience_ratio = (
            rng.uniform(0, 1.5) if experience_known else -1
        )

        education_match = (
            rng.choice([0, 1]) if education_known else -1
        )

        text_similarity = rng.uniform(0, 1)

        # Documented rubric: unavailable evidence is excluded
        # and remaining component weights are renormalized.

        components = [
            (skill_ratio, 0.55),
            (text_similarity, 0.10)
        ]

        if experience_known:
            components.append(
                (min(experience_ratio, 1), 0.20)
            )

        if education_known:
            components.append(
                (education_match, 0.15)
            )

        total_weight = sum(weight for _, weight in components)

        score = sum(
            value * weight for value, weight in components
        ) / total_weight * 100

        if score >= 75:
            label = "Suitable"
        elif score >= 50:
            label = "Partially Suitable"
        else:
            label = "Unsuitable"

        rows.append({
            "skill_match_ratio": skill_ratio,
            "experience_ratio": experience_ratio,
            "education_match": education_match,
            "text_similarity": text_similarity,
            "experience_known": experience_known,
            "education_known": education_known,
            "label": label
        })

    return pd.DataFrame(rows)


df = generate_dataset()

dataset_path = DATA_DIR / "synthetic_resume_jd.csv"
df.to_csv(dataset_path, index=False)

print("Dataset created:", dataset_path)
print("\nDataset shape:", df.shape)
print("\nClass distribution:")
print(df["label"].value_counts())


# -------------------------------------------------
# 2. Prepare features and target
# -------------------------------------------------

FEATURES = [
    "skill_match_ratio",
    "experience_ratio",
    "education_match",
    "text_similarity",
    "experience_known",
    "education_known"
]

X = df[FEATURES]
y = df["label"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# -------------------------------------------------
# 3. Define three ML models
# -------------------------------------------------

models = {

    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced"
        ))
    ]),

    "Random Forest": RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        random_state=42,
        class_weight="balanced"
    ),

    "SVM": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", SVC(
            kernel="rbf",
            C=1.0,
            class_weight="balanced"
        ))
    ])
}


# -------------------------------------------------
# 4. Train and evaluate
# -------------------------------------------------

results = []
trained_models = {}

best_model = None
best_model_name = None
best_f1 = -1

for name, model in models.items():

    print("\nTraining:", name)

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)

    precision = precision_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    recall = recall_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    f1 = f1_score(
        y_test, predictions,
        average="macro",
        zero_division=0
    )

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "Macro F1": f1
    })

    trained_models[name] = model

    print("\nClassification report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    if f1 > best_f1:
        best_f1 = f1
        best_model = model
        best_model_name = name


# -------------------------------------------------
# 5. Save model comparison
# -------------------------------------------------

results_df = pd.DataFrame(results)

print("\nMODEL COMPARISON")
print(results_df.to_string(index=False))

results_df.to_csv(
    REPORT_DIR / "model_comparison.csv",
    index=False
)

# -------------------------------------------------
# 6. Save best model
# -------------------------------------------------

joblib.dump(
    {
        "model": best_model,
        "features": FEATURES,
        "model_name": best_model_name
    },
    MODEL_DIR / "best_model.joblib"
)

print("\nBest model:", best_model_name)
print("Best macro F1:", round(best_f1, 4))


# -------------------------------------------------
# 7. Confusion matrix
# -------------------------------------------------

best_predictions = best_model.predict(X_test)

cm = confusion_matrix(
    y_test,
    best_predictions,
    labels=[
        "Unsuitable",
        "Partially Suitable",
        "Suitable"
    ]
)

plt.figure(figsize=(7, 5))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=[
        "Unsuitable",
        "Partially Suitable",
        "Suitable"
    ],
    yticklabels=[
        "Unsuitable",
        "Partially Suitable",
        "Suitable"
    ]
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Best Model - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "confusion_matrix.png"
)

plt.close()


# -------------------------------------------------
# 8. Save experiment information
# -------------------------------------------------

experiment = {
    "dataset": "Synthetic resume-JD dataset",
    "samples": len(df),
    "random_state": 42,
    "test_size": 0.20,
    "features": FEATURES,
    "models": list(models.keys()),
    "selected_model": best_model_name,
    "selection_metric": "Macro F1",
    "selected_model_macro_f1": float(best_f1),
    "label_source": (
        "Synthetic labels generated using a documented "
        "weighted suitability rubric. Not real hiring outcomes."
    )
}

with open(REPORT_DIR / "experiment_log.json", "w") as f:
    json.dump(experiment, f, indent=4)

print("\nTraining completed successfully!")
