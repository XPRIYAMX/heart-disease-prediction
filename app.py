import streamlit as st
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import shap
import matplotlib.pyplot as plt
from io import BytesIO

# PDF imports
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

# -------------------------------------------------
# Page Config
# -------------------------------------------------
st.set_page_config(
    page_title="Heart Disease AI Dashboard",
    page_icon="❤️",
    layout="wide"
)

# -------------------------------------------------
# Custom Styling
# -------------------------------------------------
st.markdown("""
<style>
body {
    background: linear-gradient(135deg, #1f4037, #99f2c8);
}
.big-title {
    font-size: 42px;
    font-weight: bold;
    text-align: center;
}
</style>
""", unsafe_allow_html=True)

# -------------------------------------------------
# Load Model & Data
# -------------------------------------------------
model = joblib.load("models/heart_disease_model.pkl")
data = pd.read_csv("data/heart.csv")

# -------------------------------------------------
# PDF Generation Function
# -------------------------------------------------
def generate_pdf(age, risk_percent):
    buffer = BytesIO()
    doc = SimpleDocTemplate(buffer)
    elements = []

    styles = getSampleStyleSheet()
    elements.append(Paragraph("<b>Heart Disease Risk Report</b>", styles['Title']))
    elements.append(Spacer(1, 20))

    risk_level = (
        "High Risk" if risk_percent >= 70 else
        "Moderate Risk" if risk_percent >= 40 else
        "Low Risk"
    )

    table_data = [
        ["Patient Age", str(age)],
        ["Risk Percentage", f"{risk_percent:.2f}%"],
        ["Risk Level", risk_level]
    ]

    table = Table(table_data, colWidths=[200, 200])
    table.setStyle(TableStyle([
        ('GRID', (0,0), (-1,-1), 1, colors.grey),
        ('ALIGN', (0,0), (-1,-1), 'CENTER')
    ]))

    elements.append(table)
    elements.append(Spacer(1, 20))
    elements.append(Paragraph(
        "Note: This is an AI-generated prediction. Please consult a medical professional.",
        styles['Normal']
    ))

    doc.build(elements)
    buffer.seek(0)
    return buffer

# -------------------------------------------------
# Sidebar Navigation
# -------------------------------------------------
st.sidebar.title("Navigation")
option = st.sidebar.radio(
    "Go to:",
    ["Prediction", "Dataset Analysis", "Model Insights"]
)

# ==========================================================
# 1️⃣ PREDICTION SECTION
# ==========================================================
if option == "Prediction":

    st.markdown('<div class="big-title">❤️ Heart Disease Prediction</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        age = st.slider("Age", 20, 100, 50)
        sex = st.selectbox("Sex", [0, 1])
        cp = st.selectbox("Chest Pain Type", [0, 1, 2, 3])
        trestbps = st.slider("Resting BP", 80, 200, 120)
        chol = st.slider("Cholesterol", 100, 600, 200)
        fbs = st.selectbox("Fasting Blood Sugar >120", [0, 1])

    with col2:
        restecg = st.selectbox("Rest ECG", [0, 1, 2])
        thalach = st.slider("Max Heart Rate", 60, 220, 150)
        exang = st.selectbox("Exercise Angina", [0, 1])
        oldpeak = st.slider("Oldpeak", 0.0, 6.0, 1.0)
        slope = st.selectbox("Slope", [0, 1, 2])
        ca = st.selectbox("Major Vessels", [0, 1, 2, 3, 4])
        thal = st.selectbox("Thal", [0, 1, 2, 3])

    if st.button("🚀 Predict Risk"):

        input_data = np.array([[age, sex, cp, trestbps, chol, fbs,
                                restecg, thalach, exang, oldpeak,
                                slope, ca, thal]])

        probability = model.predict_proba(input_data)[0][1]
        risk_percent = probability * 100

        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=risk_percent,
            title={'text': "Heart Disease Risk (%)"},
            gauge={
                'axis': {'range': [0, 100]},
                'steps': [
                    {'range': [0, 40], 'color': "green"},
                    {'range': [40, 70], 'color': "orange"},
                    {'range': [70, 100], 'color': "red"},
                ],
            }
        ))

        st.plotly_chart(fig, use_container_width=True)

        if risk_percent >= 70:
            st.error("⚠️ High Risk Detected")
        elif risk_percent >= 40:
            st.warning("⚡ Moderate Risk")
        else:
            st.success("✅ Low Risk")

        # Feature Importance
        st.subheader("Top Feature Importance")
        importances = model.feature_importances_
        fi_df = pd.DataFrame({
            "Feature": data.columns[:-1],
            "Importance": importances
        }).sort_values(by="Importance", ascending=False)

        fig2 = px.bar(fi_df.head(8),
                      x="Importance",
                      y="Feature",
                      orientation="h",
                      title="Top Influential Features")
        st.plotly_chart(fig2, use_container_width=True)
        # PDF Download
        pdf_buffer = generate_pdf(age, risk_percent)

        st.download_button(
            label="📄 Download Medical Report (PDF)",
            data=pdf_buffer,
            file_name="heart_disease_report.pdf",
            mime="application/pdf"
        )

# ==========================================================
# 2️⃣ DATASET ANALYSIS SECTION
# ==========================================================
elif option == "Dataset Analysis":

    st.title("📊 Dataset Analysis")

    fig1 = px.histogram(data, x="age", color="target",
                        title="Age Distribution by Target")
    st.plotly_chart(fig1, use_container_width=True)

    fig2 = px.box(data, x="target", y="chol",
                  title="Cholesterol vs Target")
    st.plotly_chart(fig2, use_container_width=True)

    fig3 = px.imshow(data.corr(),
                     title="Correlation Heatmap",
                     color_continuous_scale="RdBu")
    st.plotly_chart(fig3, use_container_width=True)

# ==========================================================
# 3️⃣ MODEL INSIGHTS SECTION
# ==========================================================
elif option == "Model Insights":

    st.title("🧠 Model Insights")

    st.subheader("SHAP Feature Impact")

    explainer = shap.TreeExplainer(model)
    shap_values = explainer(data.drop("target", axis=1))

    fig, ax = plt.subplots()
    shap.summary_plot(shap_values.values,
                      data.drop("target", axis=1),
                      show=False)
    st.pyplot(fig)

    st.markdown("""
    ### Model Performance Summary
    - Logistic Regression: 79%
    - Random Forest: 98.5%
    - XGBoost: 98.5%
    - Dataset Balanced
    - No Missing Values
    """)

st.sidebar.markdown("---")
st.sidebar.caption("Developed by Priyam Dubey 🚀(0873CS221087)")