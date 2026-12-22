import json

import pandas as pd
import requests
import streamlit as st

from api_client import APIClient


# -----------------------------------
# Page configuration
# -----------------------------------

st.set_page_config(
    page_title="Churn Intelligence",
    page_icon="📊",
    layout="wide"
)

api = APIClient()


# -----------------------------------
# Backend connection
# -----------------------------------

st.sidebar.title("Churn Intelligence")

backend_ready = False

try:

    health = api.health()
    readiness = api.readiness()
    model_info = api.model_info()

    backend_ready = True

    st.sidebar.success("Backend connected")

    st.sidebar.divider()

    st.sidebar.subheader("Model information")

    st.sidebar.metric(
        "Model version",
        model_info["model_version"]
    )

    st.sidebar.write(
        "**Algorithm**",
        model_info["algorithm"]
    )

    st.sidebar.write(
        "**Prediction threshold**",
        model_info["prediction_threshold"]
    )

except requests.RequestException:

    st.sidebar.error("Backend unavailable")


if st.sidebar.button("Refresh connection"):

    st.rerun()


# -----------------------------------
# Dashboard
# -----------------------------------

st.title("Customer Churn Prediction")

st.caption(
    "Estimate customer churn risk using "
    "the deployed machine learning model."
)

if not backend_ready:

    st.warning(
        "Start the FastAPI backend and refresh "
        "the connection."
    )

    st.stop()


single_tab, batch_tab = st.tabs([
    "Single Prediction",
    "Batch Prediction"
])


# -----------------------------------
# Single prediction
# -----------------------------------

with single_tab:

    st.subheader("Customer Profile")

    col1, col2, col3 = st.columns(3)

    with col1:

        st.markdown("### Demographics")

        gender = st.selectbox(
            "Gender",
            ["Male", "Female"]
        )

        senior_citizen = st.selectbox(
            "Senior citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x else "No"
        )

        partner = st.selectbox(
            "Partner",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Dependents",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (months)",
            min_value=0,
            value=12,
            step=1
        )

        contract = st.selectbox(
            "Contract",
            [
                "Month-to-month",
                "One year",
                "Two year"
            ]
        )

    with col2:

        st.markdown("### Services")

        phone_service = st.selectbox(
            "Phone service",
            ["Yes", "No"]
        )

        if phone_service == "No":

            multiple_lines = "No phone service"

        else:

            multiple_lines = st.selectbox(
                "Multiple lines",
                ["Yes", "No"]
            )

        internet_service = st.selectbox(
            "Internet service",
            ["DSL", "Fiber optic", "No"]
        )

        if internet_service == "No":

            online_security = "No internet service"
            online_backup = "No internet service"
            device_protection = "No internet service"
            tech_support = "No internet service"
            streaming_tv = "No internet service"
            streaming_movies = "No internet service"

        else:

            online_security = st.selectbox(
                "Online security",
                ["Yes", "No"]
            )

            online_backup = st.selectbox(
                "Online backup",
                ["Yes", "No"]
            )

            device_protection = st.selectbox(
                "Device protection",
                ["Yes", "No"]
            )

            tech_support = st.selectbox(
                "Tech support",
                ["Yes", "No"]
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No"]
            )

            streaming_movies = st.selectbox(
                "Streaming movies",
                ["Yes", "No"]
            )

    with col3:

        st.markdown("### Billing")

        paperless_billing = st.selectbox(
            "Paperless billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

        monthly_charges = st.number_input(
            "Monthly charges ($)",
            min_value=0.0,
            value=70.0,
            step=1.0
        )

        total_charges = st.number_input(
            "Total charges ($)",
            min_value=0.0,
            value=840.0,
            step=10.0
        )

    # Prepare request payload

    customer = {
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }

    st.divider()

    if st.button(
        "Predict Customer Churn",
        type="primary",
        use_container_width=True
    ):

        try:

            with st.spinner("Generating prediction..."):

                result = api.predict(customer)

            probability = result["churn_probability"]

            prediction = result["prediction"]

            threshold = result["prediction_threshold"]

            st.subheader("Prediction Results")

            metric1, metric2, metric3 = st.columns(3)

            metric1.metric(
                "Churn probability",
                f"{probability:.2%}"
            )

            metric2.metric(
                "Prediction threshold",
                f"{threshold:.2%}"
            )

            metric3.metric(
                "Model version",
                result["model_version"]
            )

            st.progress(float(probability))

            if prediction == 1:

                st.error("Customer predicted to churn")

            else:

                st.success("Customer predicted to stay")

            st.caption(
                "The model score is an estimate "
                "and may not be calibrated."
            )

            with st.expander("View API response"):

                st.json(result)

        except requests.HTTPError as error:

            st.error(
                f"API error: {error.response.status_code}"
            )

            st.code(error.response.text)

        except requests.RequestException as error:

            st.error(f"Connection error: {error}")


# -----------------------------------
# Batch prediction
# -----------------------------------

with batch_tab:

    st.subheader("Batch Customer Prediction")

    st.caption(
        "Upload a CSV containing customer features. "
        "Maximum 100 customers per request."
    )

    template = pd.DataFrame([customer])

    st.download_button(
        label="Download CSV template",
        data=template.to_csv(index=False),
        file_name="customer_template.csv",
        mime="text/csv"
    )

    uploaded_file = st.file_uploader(
        "Upload customer CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            st.write("Dataset preview")

            st.dataframe(
                df.head(),
                use_container_width=True
            )

            st.write(f"Total customers: {len(df)}")

            if not 1 <= len(df) <= 100:

                st.error(
                    "Upload between 1 and 100 customers."
                )

            elif st.button(
                "Run Batch Prediction",
                type="primary"
            ):

                features = df.drop(
                    columns=["customerID", "Churn"],
                    errors="ignore"
                )

                features = features.replace(
                    r"^\s*$",
                    None,
                    regex=True
                )

                customers = json.loads(
                    features.to_json(orient="records")
                )

                with st.spinner("Processing customers..."):

                    result = api.predict_batch(customers)

                predictions = pd.DataFrame(
                    result["predictions"]
                )

                output = pd.concat(
                    [
                        df.reset_index(drop=True),
                        predictions
                    ],
                    axis=1
                )

                st.session_state["batch_output"] = output

            if "batch_output" in st.session_state:

                output = st.session_state["batch_output"]

                st.success("Latest batch predictions")

                churn_count = int(
                    output["prediction"].sum()
                )

                c1, c2, c3 = st.columns(3)

                c1.metric(
                    "Customers",
                    len(output)
                )

                c2.metric(
                    "Predicted churners",
                    churn_count
                )

                c3.metric(
                    "Predicted churn rate",
                    f"{churn_count / len(output):.2%}"
                )

                st.dataframe(
                    output,
                    use_container_width=True
                )

                st.download_button(
                    label="Download predictions",
                    data=output.to_csv(index=False),
                    file_name="churn_predictions.csv",
                    mime="text/csv"
                )

        except requests.HTTPError as error:

            st.error(
                f"API error: {error.response.status_code}"
            )

            st.code(error.response.text)

        except requests.RequestException as error:

            st.error(f"Connection error: {error}")

        except (ValueError, pd.errors.ParserError) as error:

            st.error(f"Invalid CSV: {error}")
