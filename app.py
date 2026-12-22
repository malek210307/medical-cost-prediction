
import streamlit as st
import pandas as pd
import pickle
import pdfplumber
import re

# ==========================================
# MEDICAL COST PREDICTION WEB APPLICATION
# ==========================================

st.set_page_config(
    page_title="Medical Cost Prediction",
    page_icon="🏥",
    layout="centered"
)

st.title("🏥 Medical Cost Prediction System")
st.write("Upload a medical PDF to extract information and predict annual medical costs.")

# ==========================================
# LOAD MACHINE LEARNING MODEL
# ==========================================

@st.cache_resource
def load_model():
    with open("model.pkl", "rb") as file:
        return pickle.load(file)

try:
    model = load_model()
except Exception as e:
    st.error(f"Unable to load model.pkl: {e}")
    st.stop()

# ==========================================
# PDF TEXT EXTRACTION
# ==========================================

def extract_pdf_text(pdf_file):
    text = ""

    with pdfplumber.open(pdf_file) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"

    return text


# ==========================================
# EXTRACT VALUES FROM PDF
# ==========================================

def extract_value(text, patterns):
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)

        if match:
            value = match.group(1).replace(",", "")
            return float(value)

    return None


def extract_medical_data(text):

    return {
        "age": extract_value(text, [
            r"\bAge\s*[:\-]?\s*(\d+(?:\.\d+)?)"
        ]),

        "bmi": extract_value(text, [
            r"\bBMI\s*[:\-]?\s*(\d+(?:\.\d+)?)"
        ]),

        "number_of_children": extract_value(text, [
            r"(?:Number of Children|Children)\s*[:\-]?\s*(\d+)"
        ]),

        "chronic_conditions_count": extract_value(text, [
            r"(?:Chronic Conditions Count|Chronic Conditions)\s*[:\-]?\s*(\d+)"
        ]),

        "annual_doctor_visits": extract_value(text, [
            r"(?:Annual Doctor Visits|Doctor Visits)\s*[:\-]?\s*(\d+)"
        ]),

        "annual_medicine_spend": extract_value(text, [
            r"(?:Annual Medicine Spend|Medicine Spending)\s*[:\-]?\s*([\d,]+(?:\.\d+)?)"
        ])
    }


# ==========================================
# PDF UPLOAD
# ==========================================

st.header("1. Upload Medical PDF")

uploaded_file = st.file_uploader(
    "Choose a PDF file",
    type=["pdf"]
)

feature_names = [
    "age",
    "bmi",
    "number_of_children",
    "chronic_conditions_count",
    "annual_doctor_visits",
    "annual_medicine_spend"
]

if uploaded_file is not None:

    try:
        extracted_text = extract_pdf_text(uploaded_file)

        if not extracted_text.strip():
            st.warning(
                "No selectable text found. Scanned PDFs need OCR."
            )
        else:

            st.subheader("Extracted PDF Information")

            st.text_area(
                "PDF Text",
                extracted_text,
                height=180
            )

            extracted_data = extract_medical_data(extracted_text)

            st.header("2. Review and Edit Information")

            st.info(
                "Check every value before prediction. "
                "Enter missing values manually."
            )

            user_values = {}

            labels = {
                "age": "Age",
                "bmi": "BMI",
                "number_of_children": "Number of Children",
                "chronic_conditions_count": "Chronic Conditions Count",
                "annual_doctor_visits": "Annual Doctor Visits",
                "annual_medicine_spend": "Annual Medicine Spending"
            }

            for feature in feature_names:

                extracted_value = extracted_data[feature]

                default_value = (
                    float(extracted_value)
                    if extracted_value is not None
                    else 0.0
                )

                user_values[feature] = st.number_input(
                    labels[feature],
                    min_value=0.0,
                    value=default_value,
                    step=1.0,
                    key=feature
                )

            # ==========================================
            # PREDICTION
            # ==========================================

            st.header("3. Predict Medical Cost")

            if st.button(
                "Predict Annual Medical Cost",
                type="primary",
                use_container_width=True
            ):

                if user_values["age"] <= 0:
                    st.error("Please enter a valid age.")

                elif user_values["bmi"] <= 0:
                    st.error("Please enter a valid BMI.")

                else:

                    input_df = pd.DataFrame(
                        [user_values],
                        columns=feature_names
                    )

                    prediction = model.predict(input_df)[0]

                    st.success("Prediction completed!")

                    st.metric(
                        label="Predicted Annual Medical Cost",
                        value=f"{prediction:,.2f}"
                    )

                    st.subheader("Information Used by Model")
                    st.dataframe(
                        input_df,
                        use_container_width=True
                    )

                    st.caption(
                        "Educational estimate from a synthetic dataset, "
                        "not an actual medical bill or financial quote."
                    )

    except Exception as e:
        st.error(f"Error processing PDF: {e}")


# ==========================================
# MANUAL INPUT OPTION
# ==========================================

st.divider()

st.header("Or Enter Information Manually")

with st.form("manual_prediction_form"):

    age = st.number_input("Age", min_value=0.0, value=30.0)
    bmi = st.number_input("BMI", min_value=0.0, value=25.0)

    children = st.number_input(
        "Number of Children",
        min_value=0,
        value=0,
        step=1
    )

    conditions = st.number_input(
        "Chronic Conditions Count",
        min_value=0,
        value=0,
        step=1
    )

    visits = st.number_input(
        "Annual Doctor Visits",
        min_value=0,
        value=2,
        step=1
    )

    medicine_spend = st.number_input(
        "Annual Medicine Spending",
        min_value=0.0,
        value=1000.0
    )

    submitted = st.form_submit_button(
        "Predict from Manual Input",
        use_container_width=True
    )

    if submitted:

        if age <= 0 or bmi <= 0:
            st.error("Enter a valid age and BMI.")

        else:

            manual_data = pd.DataFrame({
                "age": [age],
                "bmi": [bmi],
                "number_of_children": [children],
                "chronic_conditions_count": [conditions],
                "annual_doctor_visits": [visits],
                "annual_medicine_spend": [medicine_spend]
            })

            manual_prediction = model.predict(manual_data)[0]

            st.success(
                f"Predicted Annual Medical Cost: {manual_prediction:,.2f}"
            )

            st.dataframe(
                manual_data,
                use_container_width=True
            )

st.divider()

st.caption(
    "Machine Learning Project | Multiple Linear Regression | "
    "Educational use only"
)
