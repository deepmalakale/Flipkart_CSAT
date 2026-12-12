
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


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

MODEL_DIR = "models"
RESULT_DIR = "results"

RANDOM_STATE = 42


# ============================================================
# 2. CREATE PREPROCESSING PIPELINE
# ============================================================

def create_preprocessor(X):

    numeric = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical = [
        column for column in X.columns
        if column not in numeric
    ]

    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            min_frequency=10,
            sparse_output=True,
            dtype=np.float32
        ))
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric),
            ("categorical", categorical_pipe, categorical)
        ],
        remainder="drop",
        sparse_threshold=1.0
    )

    return preprocessor


# ============================================================
# 3. TRAIN MACHINE LEARNING MODELS
# ============================================================

def train_models(X_train, y_train):

    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULT_DIR, exist_ok=True)

    y_train = pd.Series(y_train).astype(int)

    # Validate original CSAT labels
    if sorted(y_train.unique().tolist()) != [1, 2, 3, 4, 5]:

        raise ValueError(
            "Training split must contain all five CSAT labels: "
            "1, 2, 3, 4, 5."
        )

    # Stratified cross-validation
    cv = StratifiedKFold(
        n_splits=3,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    # Label encoding for XGBoost only
    encoder = LabelEncoder()

    y_xgb = encoder.fit_transform(y_train)

    joblib.dump(
        encoder,
        f"{MODEL_DIR}/label_encoder.pkl"
    )

    joblib.dump(
        np.array([1, 2, 3, 4, 5]),
        f"{MODEL_DIR}/csat_classes.pkl"
    )

    # ========================================================
    # MODEL CONFIGURATIONS
    # ========================================================

    configs = [

        # ----------------------------------------------------
        # DECISION TREE
        # ----------------------------------------------------

        (
            "Decision Tree",
            "decisiontree_model.pkl",

            Pipeline([
                ("preprocessor", create_preprocessor(X_train)),
                ("classifier", DecisionTreeClassifier(
                    random_state=RANDOM_STATE
                ))
            ]),

            {
                "classifier__max_depth": [5, 10, 15],
                "classifier__min_samples_leaf": [5, 10]
            },

            y_train
        ),

        # ----------------------------------------------------
        # RANDOM FOREST
        # ----------------------------------------------------

        (
            "Random Forest",
            "randomforest_model.pkl",

            Pipeline([
                ("preprocessor", create_preprocessor(X_train)),
                ("classifier", RandomForestClassifier(
                    random_state=RANDOM_STATE,
                    n_jobs=1
                ))
            ]),

            {
                "classifier__n_estimators": [100, 150],
                "classifier__max_depth": [10, 15],
                "classifier__min_samples_leaf": [2, 5]
            },

            y_train
        ),

        # ----------------------------------------------------
        # XGBOOST
        # ----------------------------------------------------

        (
            "XGBoost",
            "xgboost_model.pkl",

            Pipeline([
                ("preprocessor", create_preprocessor(X_train)),
                ("classifier", XGBClassifier(
                    objective="multi:softprob",
                    num_class=5,
                    eval_metric="mlogloss",
                    tree_method="hist",
                    random_state=RANDOM_STATE,
                    n_jobs=1,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=2
                ))
            ]),

            {
                "classifier__n_estimators": [100, 150],
                "classifier__max_depth": [3, 4],
                "classifier__learning_rate": [0.05, 0.1]
            },

            y_xgb
        )
    ]

    records = []

    # ========================================================
    # TRAIN EACH MODEL
    # ========================================================

    for name, filename, estimator, grid, target in configs:

        print(f"\nTraining {name}...")

        with mlflow.start_run(
            run_name=f"{name}_Training",
            nested=mlflow.active_run() is not None
        ):

            search = GridSearchCV(
                estimator=estimator,
                param_grid=grid,
                scoring="accuracy",
                cv=cv,
                n_jobs=1,
                pre_dispatch=1,
                verbose=1
            )

            search.fit(X_train, target)

            model = search.best_estimator_

            score = float(search.best_score_)

            # Save trained model locally
            model_path = os.path.join(
                MODEL_DIR,
                filename
            )

            joblib.dump(model, model_path)

            # ------------------------------------------------
            # LOG PARAMETERS AND METRICS
            # ------------------------------------------------

            mlflow.log_param("model_name", name)

            mlflow.log_param(
                "prediction_stage",
                "After Agent Response"
            )

            mlflow.log_param(
                "target",
                "CSAT Score"
            )

            mlflow.log_param("cv_folds", 3)

            mlflow.log_param("scoring", "accuracy")

            mlflow.log_params({
                key: str(value)
                for key, value in search.best_params_.items()
            })

            mlflow.log_metric(
                "best_cv_accuracy",
                score
            )

            mlflow.set_tag(
                "project",
                "Flipkart CSAT Prediction"
            )

            mlflow.set_tag(
                "prediction_stage",
                "After Agent Response"
            )

            # ------------------------------------------------
            # LOG MODEL USING CLOUDPICKLE
            # ------------------------------------------------

            mlflow.sklearn.log_model(
                sk_model=model,
                name="model",
                serialization_format="cloudpickle"
            )

            records.append({
                "Model": name,
                "CV Accuracy": score,
                "Best Parameters": str(search.best_params_)
            })

            print(f"\n{name} training completed!")

            print(
                f"Best Parameters: {search.best_params_}"
            )

            print(
                f"Best CV Accuracy: {score:.4f}"
            )

    # ========================================================
    # 4. MODEL COMPARISON
    # ========================================================

    comparison = pd.DataFrame(records)

    comparison = comparison.sort_values(
        "CV Accuracy",
        ascending=False
    )

    comparison_path = (
        f"{RESULT_DIR}/model_comparison_cv.csv"
    )

    comparison.to_csv(
        comparison_path,
        index=False
    )

    print("\nMODEL COMPARISON")

    print(comparison.to_string(index=False))

    # ========================================================
    # 5. SELECT BEST MODEL
    # ========================================================

    best_name = str(
        comparison.iloc[0]["Model"]
    )

    best_score = float(
        comparison.iloc[0]["CV Accuracy"]
    )

    filename_by_name = {
        "Decision Tree": "decisiontree_model.pkl",
        "Random Forest": "randomforest_model.pkl",
        "XGBoost": "xgboost_model.pkl"
    }

    best_model_path = os.path.join(
        MODEL_DIR,
        filename_by_name[best_name]
    )

    best_model = joblib.load(best_model_path)

    # Save selected model
    joblib.dump(
        best_model,
        f"{MODEL_DIR}/best_model.pkl"
    )

    with open(
        f"{MODEL_DIR}/best_model_name.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write(best_name)

    # ========================================================
    # 6. LOG BEST MODEL TO MLFLOW
    # ========================================================

    with mlflow.start_run(
        run_name="Best_Model_Selection",
        nested=mlflow.active_run() is not None
    ):

        mlflow.log_param(
            "selected_model",
            best_name
        )

        mlflow.log_param(
            "selection_metric",
            "CV Accuracy"
        )

        mlflow.log_metric(
            "best_cv_accuracy",
            best_score
        )

        mlflow.log_artifact(comparison_path)

        mlflow.sklearn.log_model(
            sk_model=best_model,
            name="best_model",
            serialization_format="cloudpickle"
        )

    # ========================================================
    # 7. FINAL OUTPUT
    # ========================================================

    print("\n" + "=" * 60)

    print("ALL CSAT MODELS TRAINED SUCCESSFULLY!")

    print("=" * 60)

    print("\nCV Comparison:")

    print(comparison.to_string(index=False))

    print(f"\nSelected Model: {best_name}")

    print(f"Best CV Accuracy: {best_score:.4f}")

    print("\nSaved model files:")

    print("- decisiontree_model.pkl")
    print("- randomforest_model.pkl")
    print("- xgboost_model.pkl")
    print("- best_model.pkl")
    print("- best_model_name.txt")
    print("- label_encoder.pkl")
    print("- csat_classes.pkl")
    print("- results/model_comparison_cv.csv")

    print("=" * 60)

    return best_name, best_score


# ============================================================
# 8. STANDALONE EXECUTION
# ============================================================

if __name__ == "__main__":

    from preprocessing import preprocess_and_split

    X_train, X_test, y_train, y_test, _ = (
        preprocess_and_split()
    )

    mlflow.set_tracking_uri(
        "sqlite:///mlflow.db"
    )

    mlflow.set_experiment(
        "Flipkart_CSAT_Prediction"
    )

    with mlflow.start_run(
        run_name="Standalone_Training"
    ):

        train_models(
            X_train,
            y_train
        )
