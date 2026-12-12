# Flipkart Customer Support CSAT Prediction

This project predicts the customer's CSAT score **after the support agent has responded**.

## 1. Project structure

```text
flipkart_csat_mlflow_project/
├── data/
│   └── Customer_support_data.csv   # Add your dataset here
├── models/                         # Created after training
├── results/                        # Created after EDA/evaluation
├── preprocessing.py
├── eda.py
├── train_models.py
├── evaluate_models.py
├── predict.py
├── main.py
├── app.py
└── requirements.txt
```

## 2. Dataset

Create a `data` folder and place `Customer_support_data.csv` inside it.

The project expects columns including `Issue_reported at`, `issue_responded`, and `CSAT Score`, along with the customer, product, and agent fields used in the project.

`response_time_minutes` is engineered as `issue_responded - Issue_reported at`. The raw response timestamp is not used directly. Identifiers, customer remarks, survey-response date, supervisor, and manager are excluded from model features. The target remains the original five classes (1–5) in reports and predictions; XGBoost uses a saved LabelEncoder internally and predictions are decoded back to 1–5.

## 3. Create and activate a virtual environment (macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 4. Train and evaluate all models

From the project root:

```bash
python main.py
```

This runs EDA, preprocessing, cross-validated training, test-set evaluation, and MLflow logging. It creates `models/`, `results/`, `feature_columns.json`, and `feature_selected.txt`.

## 5. Open the Streamlit application

```bash
streamlit run app.py
```

The prediction form asks for the agent response date/time so the app can calculate response time consistently with training.

## 6. Gemini AI explanation (optional)

Set the API key as an environment variable before launching Streamlit:

```bash
export GEMINI_API_KEY="your_api_key"
streamlit run app.py
```

The app uses the Gemini `gemini-2.5-flash` model. Prediction works without a Gemini key; only the optional AI explanation is unavailable.

## 7. Run a sample command-line prediction

```bash
python predict.py
```

This generates a synthetic sample from the training feature ranges and predicts a CSAT score.

## 8. View MLflow

In a separate terminal, from the project root:

```bash
mlflow ui --backend-store-uri ./mlruns
```

Then open `http://localhost:5000`.

## Notes

- No large oversampling is applied.
- Model selection uses cross-validation accuracy; test accuracy, balanced accuracy, macro F1, weighted F1, MAE, RMSE, quadratic kappa, and multiclass ROC-AUC (when calculable) are reported separately.
- Accuracy is not guaranteed. Because the CSAT classes are imbalanced, review macro F1 and balanced accuracy alongside accuracy.
