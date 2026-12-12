import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import mlflow

from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score, recall_score,
    f1_score, mean_absolute_error, mean_squared_error, cohen_kappa_score,
    roc_auc_score, classification_report, confusion_matrix
)

MODEL_DIR = "models"
RESULTS_DIR = "results"
CLASSES = [1, 2, 3, 4, 5]
MODEL_FILES = {
    "decisiontree": "decisiontree_model.pkl",
    "randomforest": "randomforest_model.pkl",
    "xgboost": "xgboost_model.pkl"
}
DISPLAY_NAMES = {
    "decisiontree": "Decision Tree",
    "randomforest": "Random Forest",
    "xgboost": "XGBoost"
}

def load_model(name):
    key = name.lower().replace(" ", "")
    if key not in MODEL_FILES:
        raise ValueError(f"Unknown model: {name}")
    return joblib.load(os.path.join(MODEL_DIR, MODEL_FILES[key]))

def decode_predictions(model_key, predictions):
    predictions = np.asarray(predictions)
    if model_key == "xgboost":
        encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
        return encoder.inverse_transform(predictions.astype(int))
    return predictions.astype(int)

def get_probabilities(model_key, model, X):
    probs = model.predict_proba(X)
    classes = model.named_steps["classifier"].classes_
    if model_key == "xgboost":
        encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.pkl"))
        classes = encoder.inverse_transform(np.asarray(classes).astype(int))
    aligned = np.zeros((len(X), len(CLASSES)))
    for i, cls in enumerate(classes):
        if int(cls) in CLASSES:
            aligned[:, CLASSES.index(int(cls))] = probs[:, i]
    return aligned

def feature_importance(model):
    try:
        preprocessor = model.named_steps["preprocessor"]
        classifier = model.named_steps["classifier"]
        names = preprocessor.get_feature_names_out()
        values = classifier.feature_importances_
        result = pd.DataFrame({"Feature": names, "Importance": values})
        result["Original Feature"] = result["Feature"].str.split("__").str[-1]
        grouped = result.groupby("Original Feature", as_index=False)["Importance"].sum()
        grouped = grouped.sort_values("Importance", ascending=False)
        grouped.to_csv(os.path.join(RESULTS_DIR, "feature_importance.csv"), index=False)
        top = grouped.head(20).sort_values("Importance")
        plt.figure(figsize=(10, 7))
        plt.barh(top["Original Feature"], top["Importance"])
        plt.title("Top Feature Importance")
        plt.xlabel("Importance")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, "feature_importance.png"), dpi=150)
        plt.close()
        return grouped
    except Exception as exc:
        print("Feature importance could not be generated:", exc)
        return pd.DataFrame(columns=["Original Feature", "Importance"])

def evaluate_models(X_test, y_test):
    os.makedirs(RESULTS_DIR, exist_ok=True)
    rows = []
    selected_name = open(os.path.join(MODEL_DIR, "best_model_name.txt"), encoding="utf-8").read().strip()

    for key in MODEL_FILES:
        model = load_model(key)
        pred = decode_predictions(key, model.predict(X_test))
        prob = get_probabilities(key, model, X_test)
        metrics = {
            "Model": DISPLAY_NAMES[key],
            "Accuracy": accuracy_score(y_test, pred),
            "Balanced Accuracy": balanced_accuracy_score(y_test, pred),
            "Macro Precision": precision_score(y_test, pred, average="macro", zero_division=0),
            "Macro Recall": recall_score(y_test, pred, average="macro", zero_division=0),
            "Macro F1": f1_score(y_test, pred, average="macro", zero_division=0),
            "Weighted F1": f1_score(y_test, pred, average="weighted", zero_division=0),
            "MAE": mean_absolute_error(y_test, pred),
            "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
            "Quadratic Kappa": cohen_kappa_score(y_test, pred, weights="quadratic")
        }
        try:
            metrics["ROC AUC"] = roc_auc_score(
                y_test, prob, labels=CLASSES, multi_class="ovr", average="macro"
            )
        except ValueError:
            metrics["ROC AUC"] = np.nan

        rows.append(metrics)
        keyname = key
        pd.DataFrame(classification_report(
            y_test, pred, labels=CLASSES, output_dict=True, zero_division=0
        )).transpose().to_csv(os.path.join(RESULTS_DIR, f"{keyname}_classification_report.csv"))

        cm = confusion_matrix(y_test, pred, labels=CLASSES)
        pd.DataFrame(cm, index=CLASSES, columns=CLASSES).to_csv(
            os.path.join(RESULTS_DIR, f"{keyname}_confusion_matrix.csv")
        )
        plt.figure(figsize=(6, 5))
        plt.imshow(cm)
        plt.title(f"{DISPLAY_NAMES[key]} Confusion Matrix")
        plt.xlabel("Predicted CSAT")
        plt.ylabel("Actual CSAT")
        plt.xticks(range(5), CLASSES)
        plt.yticks(range(5), CLASSES)
        for i in range(5):
            for j in range(5):
                plt.text(j, i, cm[i, j], ha="center", va="center")
        plt.tight_layout()
        plt.savefig(os.path.join(RESULTS_DIR, f"{keyname}_confusion_matrix.png"), dpi=150)
        plt.close()

        pd.DataFrame({
            "Actual CSAT": np.asarray(y_test),
            "Predicted CSAT": pred,
            "Correct": np.asarray(y_test) == pred
        }, index=X_test.index).to_csv(os.path.join(RESULTS_DIR, f"{keyname}_predictions.csv"))

        if mlflow.active_run():
            for metric, value in metrics.items():
                if metric != "Model" and np.isfinite(float(value)):
                    mlflow.log_metric(f"{keyname}_test_{metric.lower().replace(' ', '_')}", float(value))

    comparison = pd.DataFrame(rows)
    comparison.to_csv(os.path.join(RESULTS_DIR, "final_model_comparison.csv"), index=False)

    best_key = selected_name.lower().replace(" ", "")
    best_model = load_model(best_key)
    importance = feature_importance(best_model)
    if not importance.empty:
        with open(os.path.join(RESULTS_DIR, "project_conclusion.txt"), "w", encoding="utf-8") as f:
            f.write(f"Model selected using cross-validation accuracy: {selected_name}\n")
            f.write("The highest-ranked features by model importance are:\n")
            f.write(importance.head(10).to_string(index=False))
            f.write("\nFeature importance is model-specific and does not establish causation.\n")

    return comparison

if __name__ == "__main__":
    from preprocessing import preprocess_and_split
    X_train, X_test, y_train, y_test, _ = preprocess_and_split()
    print(evaluate_models(X_test, y_test))
