
import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from datetime import datetime, date, time
from google import genai
from sklearn.metrics import accuracy_score, confusion_matrix


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Flipkart CSAT Prediction",
    page_icon="📊",
    layout="wide"
)


# ============================================================
# 2. PROJECT PATHS AND CONFIGURATION
# ============================================================

MODEL_DIR = "models"
DATA_PATH = "data/Customer_support_data.csv"
FEATURE_COLUMNS_PATH = "feature_columns.json"

GEMINI_MODEL = "gemini-3.5-flash-lite"


# ============================================================
# 3. LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():

    model_path = os.path.join(MODEL_DIR, "best_model.pkl")
    name_path = os.path.join(MODEL_DIR, "best_model_name.txt")
    encoder_path = os.path.join(MODEL_DIR, "label_encoder.pkl")

    model = joblib.load(model_path)

    with open(name_path, "r", encoding="utf-8") as file:
        model_name = file.read().strip()

    encoder = None

    if os.path.exists(encoder_path):
        encoder = joblib.load(encoder_path)

    return model, model_name, encoder


# ============================================================
# 4. LOAD ORIGINAL DATASET
# ============================================================

@st.cache_data
def load_source_data():

    df = pd.read_csv(DATA_PATH)

    df.columns = [str(col).strip() for col in df.columns]

    return df


# ============================================================
# 5. LOAD TEST DATA
# ============================================================

@st.cache_data
def load_validation_data():

    from preprocessing import preprocess_and_split

    _, X_test, _, y_test, _ = preprocess_and_split()

    return X_test, y_test


# ============================================================
# 6. LOAD FEATURE COLUMNS
# ============================================================

def load_feature_columns():

    with open(FEATURE_COLUMNS_PATH, "r", encoding="utf-8") as file:
        feature_columns = json.load(file)

    return feature_columns


# ============================================================
# 7. DECODE PREDICTION
# ============================================================

def decode_prediction(raw_prediction, model_name, encoder):

    value = int(raw_prediction)

    if model_name.lower() == "xgboost":

        if encoder is None:
            raise ValueError(
                "Label encoder is missing. Please check models/label_encoder.pkl."
            )

        value = int(
            encoder.inverse_transform([value])[0]
        )

    return value


# ============================================================
# 8. GEMINI API KEY
# ============================================================

def get_gemini_api_key():

    api_key = os.getenv("GEMINI_API_KEY")

    if api_key:
        return api_key

    try:
        api_key = st.secrets.get("GEMINI_API_KEY", None)

    except Exception:
        api_key = None

    return api_key


# ============================================================
# 9. GEMINI AI INSIGHT
# ============================================================

def gemini_insight(score, model_name, input_data):

    api_key = get_gemini_api_key()

    if not api_key:

        return (
            "Gemini API key is not configured. "
            "Add GEMINI_API_KEY to .streamlit/secrets.toml "
            "to enable AI-generated insights."
        )

    try:

        client = genai.Client(api_key=api_key)

        prompt = f"""
You are explaining a machine-learning customer-support CSAT prediction.

Predicted CSAT score: {score}/5.
Model used: {model_name}.

Input features:
{input_data.to_dict(orient='records')[0]}

Explain the prediction in simple business language.

Instructions:
1. Explain what the predicted CSAT score means.
2. Mention relevant customer-support information from the input.
3. Suggest practical ways to improve customer satisfaction.
4. Do not claim causation.
5. Do not guarantee the customer's actual satisfaction.
6. Do not change or reinterpret the predicted score.
7. Clearly mention that this is a machine-learning estimate,
   not an actual customer survey response.
"""

        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )

        return response.text or "No AI insight was returned."

    except Exception as exc:

        return f"Gemini insight unavailable: {exc}"


# ============================================================
# 10. PREDICTION TAB
# ============================================================

def prediction_tab():

    st.subheader("Predict Customer Satisfaction")

    st.write(
        "Predict the customer's CSAT score after the support agent "
        "has responded to the reported issue."
    )

    try:

        df = load_source_data()

        model, model_name, encoder = load_model()

        feature_columns = load_feature_columns()

    except Exception as exc:

        st.error(f"Unable to load project files: {exc}")

        st.info(
            "Please run main.py first to train the models "
            "and generate the required project files."
        )

        return

    # --------------------------------------------------------
    # Dropdown options
    # --------------------------------------------------------

    def options(column):

        if column not in df.columns:
            return ["Unknown"]

        values = (
            df[column]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        values = sorted(values)

        return values if values else ["Unknown"]

    # --------------------------------------------------------
    # Prediction form
    # --------------------------------------------------------

    with st.form("prediction_form"):

        left, right = st.columns(2)

        with left:

            st.markdown("### Customer and Agent Details")

            channel = st.selectbox(
                "Channel",
                options("channel_name")
            )

            category = st.selectbox(
                "Category",
                options("category")
            )

            subcategory = st.selectbox(
                "Sub-category",
                options("Sub-category")
            )

            city = st.selectbox(
                "Customer City",
                options("Customer_City")
            )

            product = st.selectbox(
                "Product Category",
                options("Product_category")
            )

            item_price = st.number_input(
                "Item Price",
                min_value=0.0,
                value=1000.0
            )

            agent = st.selectbox(
                "Agent Name",
                options("Agent_name")
            )

            tenure = st.selectbox(
                "Tenure Bucket",
                options("Tenure Bucket")
            )

            shift = st.selectbox(
                "Agent Shift",
                options("Agent Shift")
            )

        with right:

            st.markdown("### Issue and Response Details")

            handling = st.number_input(
                "Connected Handling Time",
                min_value=0.0,
                value=5.0
            )

            order_date = st.date_input(
                "Order Date",
                value=date.today()
            )

            order_time = st.time_input(
                "Order Time",
                value=time(10, 0)
            )

            issue_date = st.date_input(
                "Issue Reported Date",
                value=date.today()
            )

            issue_time = st.time_input(
                "Issue Reported Time",
                value=time(10, 30)
            )

            response_date = st.date_input(
                "Agent Response Date",
                value=date.today()
            )

            response_time = st.time_input(
                "Agent Response Time",
                value=time(10, 40)
            )

        submitted = st.form_submit_button(
            "Predict CSAT",
            type="primary",
            use_container_width=True
        )

    # --------------------------------------------------------
    # Generate prediction
    # --------------------------------------------------------

    if submitted:

        order_dt = datetime.combine(
            order_date,
            order_time
        )

        issue_dt = datetime.combine(
            issue_date,
            issue_time
        )

        response_dt = datetime.combine(
            response_date,
            response_time
        )

        response_minutes = (
            response_dt - issue_dt
        ).total_seconds() / 60

        order_issue_hours = (
            issue_dt - order_dt
        ).total_seconds() / 3600

        if response_minutes < 0:

            st.error(
                "Agent response date/time cannot be earlier "
                "than issue-reported date/time."
            )

            return

        if order_issue_hours < 0:

            st.error(
                "Issue-reported date/time cannot be earlier "
                "than order date/time."
            )

            return

        # ----------------------------------------------------
        # Construct model input
        # ----------------------------------------------------

        supplied = {

            "channel_name": channel,

            "category": category,

            "Sub-category": subcategory,

            "Customer_City": city,

            "Product_category": product,

            "Item_price": item_price,

            "connected_handling_time": handling,

            "Agent_name": agent,

            "Tenure Bucket": tenure,

            "Agent Shift": shift,

            "response_time_minutes": response_minutes,

            "reported_hour": issue_dt.hour,

            "reported_day_of_week": issue_dt.weekday(),

            "reported_month": issue_dt.month,

            "is_weekend": int(issue_dt.weekday() >= 5),

            "order_to_issue_hours": order_issue_hours
        }

        model_input = pd.DataFrame(
            [
                {
                    col: supplied.get(col, np.nan)
                    for col in feature_columns
                }
            ],
            columns=feature_columns
        )

        # ----------------------------------------------------
        # Predict CSAT
        # ----------------------------------------------------

        try:

            raw_prediction = model.predict(model_input)[0]

            score = decode_prediction(
                raw_prediction,
                model_name,
                encoder
            )

        except Exception as exc:

            st.error(f"Prediction failed: {exc}")

            return

        descriptions = {

            1: "Very Dissatisfied",

            2: "Dissatisfied",

            3: "Neutral",

            4: "Satisfied",

            5: "Very Satisfied"
        }

        st.divider()

        st.subheader("Prediction Result")

        st.success(
            f"Predicted CSAT: {score}/5 — "
            f"{descriptions.get(score, '')}"
        )

        st.caption(
            f"Model used: {model_name}. "
            "This is a machine-learning prediction, "
            "not an actual customer survey score."
        )

        # ----------------------------------------------------
        # Gemini explanation
        # ----------------------------------------------------

        st.subheader("AI-Generated Explanation")

        with st.spinner("Generating AI insight..."):

            insight = gemini_insight(
                score,
                model_name,
                model_input
            )

        st.write(insight)

        # ----------------------------------------------------
        # Display model input
        # ----------------------------------------------------

        with st.expander("View Model Input"):

            st.dataframe(
                model_input,
                use_container_width=True
            )


# ============================================================
# 11. ACTUAL VS PREDICTED TAB
# ============================================================

def validation_tab():

    st.subheader("Actual vs Predicted CSAT")

    st.write(
        "View the original test dataset along with the actual "
        "CSAT scores and model-predicted CSAT scores."
    )

    try:

        # ----------------------------------------------------
        # Load original dataset
        # ----------------------------------------------------

        df = load_source_data()

        # ----------------------------------------------------
        # Load test dataset
        # ----------------------------------------------------

        X_test, y_test = load_validation_data()

        # ----------------------------------------------------
        # Load model
        # ----------------------------------------------------

        model, model_name, encoder = load_model()

        # ----------------------------------------------------
        # Generate predictions
        # ----------------------------------------------------

        raw_predictions = model.predict(X_test)

        if model_name.lower() == "xgboost":

            if encoder is None:

                raise ValueError(
                    "Label encoder is missing. "
                    "Check models/label_encoder.pkl."
                )

            predictions = encoder.inverse_transform(
                np.asarray(raw_predictions).astype(int)
            )

        else:

            predictions = np.asarray(
                raw_predictions
            ).astype(int)

        # ----------------------------------------------------
        # Retrieve corresponding original test records
        # ----------------------------------------------------

        if not X_test.index.isin(df.index).all():

            raise ValueError(
                "Test dataset indices do not match the original "
                "dataset. Check preprocessing.py to ensure that "
                "original row indices are preserved."
            )

        results = df.loc[X_test.index].copy()

        # ----------------------------------------------------
        # Add original source row index
        # ----------------------------------------------------

        results.insert(
            0,
            "Source_Row_Index",
            X_test.index
        )

        # ----------------------------------------------------
        # Add actual and predicted CSAT
        # ----------------------------------------------------

        if "CSAT Score" in results.columns:

            results = results.drop(
                columns=["CSAT Score"]
            )

        results["Actual CSAT"] = np.asarray(y_test)

        results["Predicted CSAT"] = predictions

        # ----------------------------------------------------
        # Compare predictions
        # ----------------------------------------------------

        results["Prediction Result"] = np.where(

            results["Actual CSAT"] == results["Predicted CSAT"],

            "Correct",

            "Incorrect"
        )

        results["Score Difference"] = (

            results["Predicted CSAT"] - results["Actual CSAT"]

        )

        # ----------------------------------------------------
        # Evaluation metrics
        # ----------------------------------------------------

        accuracy = accuracy_score(
            y_test,
            predictions
        )

        total_records = len(results)

        correct_predictions = (
            results["Prediction Result"] == "Correct"
        ).sum()

        incorrect_predictions = (
            results["Prediction Result"] == "Incorrect"
        ).sum()

        col1, col2, col3, col4 = st.columns(4)

        col1.metric(
            "Validation Records",
            f"{total_records:,}"
        )

        col2.metric(
            "Correct Predictions",
            f"{correct_predictions:,}"
        )

        col3.metric(
            "Incorrect Predictions",
            f"{incorrect_predictions:,}"
        )

        col4.metric(
            "Test Accuracy",
            f"{accuracy:.2%}"
        )

        st.divider()

        # ----------------------------------------------------
        # Filters
        # ----------------------------------------------------

        st.subheader("Filter Validation Records")

        f1, f2, f3 = st.columns(3)

        with f1:

            actual_filter = st.multiselect(
                "Actual CSAT",
                [1, 2, 3, 4, 5],
                default=[1, 2, 3, 4, 5]
            )

        with f2:

            predicted_filter = st.multiselect(
                "Predicted CSAT",
                [1, 2, 3, 4, 5],
                default=[1, 2, 3, 4, 5]
            )

        with f3:

            result_filter = st.multiselect(
                "Prediction Result",
                ["Correct", "Incorrect"],
                default=["Correct", "Incorrect"]
            )

        filtered = results[

            results["Actual CSAT"].isin(actual_filter)

            & results["Predicted CSAT"].isin(predicted_filter)

            & results["Prediction Result"].isin(result_filter)

        ]

        # ----------------------------------------------------
        # Display complete original test dataset
        # ----------------------------------------------------

        st.divider()

        st.subheader("Original Test Dataset with Predictions")

        st.write(
            f"Displaying {len(filtered):,} records "
            f"out of {total_records:,} test records."
        )

        st.dataframe(
            filtered,
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # Download dataset
        # ----------------------------------------------------

        st.download_button(

            label="Download Actual vs Predicted Dataset",

            data=filtered.to_csv(
                index=False
            ).encode("utf-8"),

            file_name="flipkart_actual_vs_predicted_dataset.csv",

            mime="text/csv",

            use_container_width=True
        )

        st.divider()

        # ----------------------------------------------------
        # Confusion matrix
        # ----------------------------------------------------

        st.subheader("Confusion Matrix")

        cm = confusion_matrix(
            y_test,
            predictions,
            labels=[1, 2, 3, 4, 5]
        )

        cm_df = pd.DataFrame(

            cm,

            index=[
                f"Actual {i}"
                for i in range(1, 6)
            ],

            columns=[
                f"Predicted {i}"
                for i in range(1, 6)
            ]
        )

        st.dataframe(
            cm_df,
            use_container_width=True
        )

        st.caption(
            f"Validation model: {model_name}"
        )

        st.caption(
            "Predictions are generated using the trained model "
            "on the held-out test dataset."
        )

    except Exception as exc:

        st.error(
            f"Unable to generate validation results: {exc}"
        )


# ============================================================
# 12. MAIN APPLICATION
# ============================================================

def main():

    st.title(
        "Flipkart Customer Support CSAT Prediction"
    )

    st.write(
        "Multiclass Customer Satisfaction (CSAT) prediction "
        "using machine learning, MLflow and Generative AI."
    )

    tab1, tab2 = st.tabs(
        [
            "Predict CSAT",
            "Actual vs Predicted"
        ]
    )

    with tab1:

        prediction_tab()

    with tab2:

        validation_tab()


# ============================================================
# 13. RUN APPLICATION
# ============================================================

if __name__ == "__main__":

    main()
