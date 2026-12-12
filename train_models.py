import os
import joblib
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, LabelEncoder
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

MODEL_DIR = "models"
RESULT_DIR = "results"
RANDOM_STATE = 42

def create_preprocessor(X):
    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in X.columns if c not in numeric]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore", min_frequency=10,
            sparse_output=True, dtype=np.float32
        ))
    ])
    return ColumnTransformer([
        ("numeric", numeric_pipe, numeric),
        ("categorical", categorical_pipe, categorical)
    ], remainder="drop", sparse_threshold=1.0)

def train_models(X_train, y_train):
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    y_train = pd.Series(y_train).astype(int)
    if sorted(y_train.unique().tolist()) != [1, 2, 3, 4, 5]:
        raise ValueError("Training split must contain all five CSAT labels: 1, 2, 3, 4, 5.")

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
    encoder = LabelEncoder()
    y_xgb = encoder.fit_transform(y_train)
    joblib.dump(encoder, f"{MODEL_DIR}/label_encoder.pkl")
    joblib.dump(np.array([1, 2, 3, 4, 5]), f"{MODEL_DIR}/csat_classes.pkl")

    configs = [
        ("Decision Tree", "decisiontree_model.pkl",
         Pipeline([("preprocessor", create_preprocessor(X_train)),
                   ("classifier", DecisionTreeClassifier(random_state=RANDOM_STATE))]),
         {"classifier__max_depth": [5, 10, 15],
          "classifier__min_samples_leaf": [5, 10]}, y_train),
        ("Random Forest", "randomforest_model.pkl",
         Pipeline([("preprocessor", create_preprocessor(X_train)),
                   ("classifier", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1))]),
         {"classifier__n_estimators": [100, 150],
          "classifier__max_depth": [10, 15],
          "classifier__min_samples_leaf": [2, 5]}, y_train),
        ("XGBoost", "xgboost_model.pkl",
         Pipeline([("preprocessor", create_preprocessor(X_train)),
                   ("classifier", XGBClassifier(
                       objective="multi:softprob", num_class=5,
                       eval_metric="mlogloss", tree_method="hist",
                       random_state=RANDOM_STATE, n_jobs=1,
                       subsample=0.8, colsample_bytree=0.8, reg_lambda=2
                   ))]),
         {"classifier__n_estimators": [100, 150],
          "classifier__max_depth": [3, 4],
          "classifier__learning_rate": [0.05, 0.1]}, y_xgb)
    ]

    records = []
    for name, filename, estimator, grid, target in configs:
        print(f"\nTraining {name}...")
        with mlflow.start_run(run_name=f"{name}_Training",
                              nested=mlflow.active_run() is not None):
            search = GridSearchCV(
                estimator, grid, scoring="accuracy", cv=cv,
                n_jobs=1, pre_dispatch=1, verbose=1
            )
            search.fit(X_train, target)
            model = search.best_estimator_
            score = float(search.best_score_)
            joblib.dump(model, os.path.join(MODEL_DIR, filename))

            mlflow.log_param("model_name", name)
            mlflow.log_param("prediction_stage", "After Agent Response")
            mlflow.log_param("target", "CSAT Score")
            mlflow.log_param("cv_folds", 3)
            mlflow.log_param("scoring", "accuracy")
            mlflow.log_params({k: str(v) for k, v in search.best_params_.items()})
            mlflow.log_metric("best_cv_accuracy", score)
            mlflow.set_tag("project", "Flipkart CSAT Prediction")
            mlflow.set_tag("prediction_stage", "After Agent Response")
            mlflow.sklearn.log_model(model, artifact_path="model")

            records.append({
                "Model": name,
                "CV Accuracy": score,
                "Best Parameters": str(search.best_params_)
            })
            print(f"{name} CV accuracy: {score:.4f}")

    comparison = pd.DataFrame(records).sort_values("CV Accuracy", ascending=False)
    comparison.to_csv(f"{RESULT_DIR}/model_comparison_cv.csv", index=False)

    best_name = str(comparison.iloc[0]["Model"])
    best_score = float(comparison.iloc[0]["CV Accuracy"])
    filename_by_name = {
        "Decision Tree": "decisiontree_model.pkl",
        "Random Forest": "randomforest_model.pkl",
        "XGBoost": "xgboost_model.pkl"
    }
    best_model = joblib.load(os.path.join(MODEL_DIR, filename_by_name[best_name]))
    joblib.dump(best_model, f"{MODEL_DIR}/best_model.pkl")
    with open(f"{MODEL_DIR}/best_model_name.txt", "w", encoding="utf-8") as f:
        f.write(best_name)

    with mlflow.start_run(run_name="Best_Model_Selection",
                          nested=mlflow.active_run() is not None):
        mlflow.log_param("selected_model", best_name)
        mlflow.log_param("selection_metric", "CV Accuracy")
        mlflow.log_metric("best_cv_accuracy", best_score)
        mlflow.log_artifact(f"{RESULT_DIR}/model_comparison_cv.csv")
        mlflow.sklearn.log_model(best_model, artifact_path="best_model")

    print("\nCV comparison:\n", comparison.to_string(index=False))
    print(f"\nSelected model: {best_name} | CV accuracy: {best_score:.4f}")
    return best_name, best_score

if __name__ == "__main__":
    from preprocessing import preprocess_and_split
    X_train, X_test, y_train, y_test, _ = preprocess_and_split()
    mlflow.set_tracking_uri("file:./mlruns")
    mlflow.set_experiment("Flipkart_CSAT_Prediction")
    with mlflow.start_run(run_name="Standalone_Training"):
        train_models(X_train, y_train)
