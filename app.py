
import streamlit as st
import pandas as pd
import joblib

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Heart Disease Prediction Using AI",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# LOAD MODEL AND DATASET
# --------------------------------------------------

model = joblib.load("heart_disease_model.pkl")
data = pd.read_csv("heart.csv")

features = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal"
]

# Find a real dataset example predicted as class 1
positive_data = data[data["condition"] == 1][features]
positive_predictions = model.predict(positive_data)

matching_rows = positive_data[
    positive_predictions == 1
]

demo_row = (
    matching_rows.iloc[0]
    if not matching_rows.empty
    else None
)

# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>

.stApp {
    background-color: #101820;
    color: #E8EEF2;
}

[data-testid="stSidebar"] {
    background-color: #17242C;
    border-right: 1px solid #30434A;
}

[data-testid="stSidebar"] * {
    color: #E8EEF2;
}

h1, h2, h3 {
    color: #F2F6F8 !important;
}

p, label {
    color: #C1CDD2;
}

div[data-testid="stMetric"] {
    background: #1D2B32;
    border: 1px solid #30434A;
    padding: 18px;
    border-radius: 12px;
}

div[data-testid="stMetricValue"] {
    color: #39D6C0;
}

.stButton > button,
.stFormSubmitButton > button {
    background-color: #19A995;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background-color: #138C7D;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("# ❤️ HEARTCARE AI")
    st.caption("HEART DISEASE PREDICTION SYSTEM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Heart Disease Prediction",
            "Project Details"
        ]
    )

    st.divider()

    st.caption("MACHINE LEARNING APPLICATION")
    st.caption("Python | Scikit-learn | Streamlit")

# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.title("Heart Disease Prediction Using AI")

    st.write(
        "An intelligent Machine Learning application "
        "designed to analyse health-related attributes "
        "and generate heart disease predictions."
    )

    st.info(
        "Welcome to the Heart Disease Prediction System."
    )

    st.subheader("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Dataset Records", len(data))
    col2.metric("Input Features", len(features))
    col3.metric("Model Accuracy", "91.67%")

    st.divider()

    left, right = st.columns(2)

    with left:
        st.subheader("Dataset Distribution")

        class_counts = (
            data["condition"]
            .value_counts()
            .sort_index()
        )

        class_counts.index = [
            "Class 0 - No disease indicated",
            "Class 1 - Disease indicated"
        ]

        st.bar_chart(class_counts)

    with right:
        st.subheader("Model Information")

        st.write("**Algorithm:** Logistic Regression")
        st.write("**Preprocessing:** StandardScaler")
        st.write("**Dataset Size:** 297 records")
        st.write("**Input Variables:** 13")
        st.write("**Target Variable:** condition")

    st.divider()

    st.subheader("How the System Works")

    step1, step2, step3 = st.columns(3)

    step1.markdown("### 01")
    step1.write("Enter health-related details.")

    step2.markdown("### 02")
    step2.write("Machine Learning model analyses the inputs.")

    step3.markdown("### 03")
    step3.write("View the generated prediction.")

    st.warning(
        "This is an academic project and not a medical "
        "diagnostic tool."
    )

# --------------------------------------------------
# PREDICTION PAGE
# --------------------------------------------------

elif page == "Heart Disease Prediction":

    st.title("Heart Disease Prediction")

    st.write(
        "Enter the required health-related information "
        "to generate a prediction."
    )

    st.info(
        "You can enter your own sample values or load "
        "a demonstration example predicted as class 1."
    )

    input_mode = st.radio(
        "Choose Input Mode",
        [
            "Manual Input",
            "Load Positive Demo Example"
        ],
        horizontal=True
    )

    if input_mode == "Load Positive Demo Example":

        if demo_row is None:
            st.error("No matching positive example was found.")
            defaults = data.iloc[0]
        else:
            defaults = demo_row
            st.success(
                "A real dataset example predicted as class 1 "
                "has been loaded."
            )

    else:
        defaults = data[features].median()

    st.divider()

    st.subheader("1. Personal Information")

    with st.form("prediction_form"):

        col1, col2 = st.columns(2)

        with col1:
            age = st.number_input(
                "Age",
                min_value=1,
                max_value=120,
                value=int(defaults["age"])
            )

        with col2:
            sex_options = sorted(data["sex"].unique().tolist())

            sex = st.selectbox(
                "Sex (encoded)",
                sex_options,
                index=sex_options.index(defaults["sex"])
            )

        st.divider()

        st.subheader("2. Blood Measurements")

        col1, col2 = st.columns(2)

        with col1:
            trestbps = st.number_input(
                "Resting Blood Pressure",
                min_value=1,
                value=int(defaults["trestbps"])
            )

            chol = st.number_input(
                "Cholesterol",
                min_value=1,
                value=int(defaults["chol"])
            )

        with col2:
            fbs_options = sorted(data["fbs"].unique().tolist())

            fbs = st.selectbox(
                "Fasting Blood Sugar (encoded)",
                fbs_options,
                index=fbs_options.index(defaults["fbs"])
            )

            thalach = st.number_input(
                "Maximum Heart Rate",
                min_value=1,
                value=int(defaults["thalach"])
            )

        st.divider()

        st.subheader("3. Heart-Related Attributes")

        col1, col2 = st.columns(2)

        with col1:
            cp_options = sorted(data["cp"].unique().tolist())

            cp = st.selectbox(
                "Chest Pain Type (encoded)",
                cp_options,
                index=cp_options.index(defaults["cp"])
            )

            restecg_options = sorted(data["restecg"].unique().tolist())

            restecg = st.selectbox(
                "Resting ECG (encoded)",
                restecg_options,
                index=restecg_options.index(defaults["restecg"])
            )

            exang_options = sorted(data["exang"].unique().tolist())

            exang = st.selectbox(
                "Exercise Induced Angina (encoded)",
                exang_options,
                index=exang_options.index(defaults["exang"])
            )

        with col2:
            oldpeak = st.number_input(
                "Oldpeak",
                min_value=0.0,
                value=float(defaults["oldpeak"]),
                step=0.1
            )

            slope_options = sorted(data["slope"].unique().tolist())

            slope = st.selectbox(
                "Slope (encoded)",
                slope_options,
                index=slope_options.index(defaults["slope"])
            )

            ca_options = sorted(data["ca"].unique().tolist())

            ca = st.selectbox(
                "Major Vessels (encoded)",
                ca_options,
                index=ca_options.index(defaults["ca"])
            )

        st.divider()

        st.subheader("4. Additional Attribute")

        thal_options = sorted(data["thal"].unique().tolist())

        thal = st.selectbox(
            "Thal (encoded)",
            thal_options,
            index=thal_options.index(defaults["thal"])
        )

        st.caption(
            "Encoded categorical values are displayed as numeric "
            "codes. Their medical meanings are not inferred here."
        )

        submit = st.form_submit_button(
            "Generate Prediction",
            use_container_width=True
        )

    if submit:

        input_data = pd.DataFrame(
            [[
                age, sex, cp, trestbps, chol,
                fbs, restecg, thalach, exang,
                oldpeak, slope, ca, thal
            ]],
            columns=features
        )

        prediction = model.predict(input_data)

        st.divider()
        st.subheader("Prediction Result")

        if prediction[0] == 1:

            st.error(
                "Class 1: Heart disease indicated by the model."
            )

        else:

            st.success(
                "Class 0: No heart disease indicated by the model."
            )

            st.subheader("Measurement Insights")

        measurements = [
            ("Age", "age", "years"),
            ("Resting Blood Pressure", "trestbps", "mmHg"),
            ("Cholesterol", "chol", "mg/dL"),
            ("Maximum Heart Rate", "thalach", "bpm"),
            ("Oldpeak", "oldpeak", "")
        ]

        insight_rows = []

        for label, column, unit in measurements:
            entered_value = float(input_data[column].iloc[0])
            dataset_median = float(data[column].median())

            if entered_value > dataset_median:
                comparison = "Above dataset median"
            elif entered_value < dataset_median:
                comparison = "Below dataset median"
            else:
                comparison = "Equal to dataset median"

            insight_rows.append({
                "Measurement": label,
                "Entered Value": f"{entered_value:g} {unit}",
                "Dataset Median": f"{dataset_median:.1f} {unit}",
                "Comparison": comparison
            })

        st.dataframe(
            pd.DataFrame(insight_rows),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "These comparisons are based on the project dataset. "
            "Above or below the dataset median does not mean medically "
            "high, low, normal or abnormal."
        )

        st.caption(
            "This result is a Machine Learning prediction based "
            "on the supplied dataset. It is not a medical diagnosis."
        )

# --------------------------------------------------
# PROJECT DETAILS
# --------------------------------------------------

elif page == "Project Details":

    st.title("Project Details")

    st.write(
        "Academic information and project identification."
    )

    st.divider()

    st.subheader("Project Information")

    st.write("**Project Name:** Heart Disease Prediction Using AI")

    st.write("**Degree:** Bachelor of Computer Applications (BCA)")

    st.write("**Internship Domain:** Generative Artificial Intelligence")

    st.divider()

    st.subheader("Developed By")

    st.markdown("### Ganashree K.S.")

    st.divider()

    st.subheader("Technologies Used")

    tech1, tech2, tech3 = st.columns(3)

    tech1.markdown("**Python**")
    tech1.caption("Programming language")

    tech2.markdown("**Scikit-learn**")
    tech2.caption("Machine Learning")

    tech3.markdown("**Streamlit**")
    tech3.caption("Web application")

    st.caption(
        "Heart Disease Prediction Using AI | Academic Project"
    )
