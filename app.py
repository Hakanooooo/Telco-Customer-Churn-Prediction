import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ==============================
# 1. 网页基本设置
# ==============================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)

# ==============================
# 2. 加载模型
# ==============================

@st.cache_resource
def load_model():
    path = Path(__file__).parent / "models" / "churn_model.pkl"
    return joblib.load(path)

model = load_model()

# ==============================
# 3. 网页标题
# ==============================

st.title("📊 Telco Customer Churn Prediction")

st.write(
    "A machine learning application for predicting "
    "customer churn in the telecommunications industry."
)

st.divider()

# ==============================
# 4. 侧边栏
# ==============================

st.sidebar.title("Model Information")

st.sidebar.write("**Algorithm**")
st.sidebar.write("Logistic Regression")

st.sidebar.divider()

st.sidebar.subheader("Test Set Performance")

st.sidebar.metric("Accuracy", "80.55%")
st.sidebar.metric("Precision", "65.72%")
st.sidebar.metric("Recall", "55.88%")
st.sidebar.metric("F1 Score", "60.40%")
st.sidebar.metric("ROC-AUC", "0.8420")

st.sidebar.divider()

st.sidebar.caption(
    "Dataset: IBM Telco Customer Churn"
)

# ==============================
# 5. 客户基本信息
# ==============================

st.subheader("👤 Customer Information")

col1, col2, col3 = st.columns(3)

with col1:
    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    senior = st.selectbox(
        "Senior Citizen",
        ["No", "Yes"]
    )

with col2:
    partner = st.selectbox(
        "Partner",
        ["No", "Yes"]
    )

    dependents = st.selectbox(
        "Dependents",
        ["No", "Yes"]
    )

with col3:
    tenure = st.slider(
        "Tenure (Months)",
        0, 72, 12
    )

st.divider()

# ==============================
# 6. 服务信息
# ==============================

st.subheader("🌐 Service Information")

col1, col2, col3 = st.columns(3)

with col1:
    phone = st.selectbox(
        "Phone Service",
        ["Yes", "No"]
    )

    if phone == "Yes":
        multiple = st.selectbox(
            "Multiple Lines",
            ["No", "Yes"]
        )
    else:
        multiple = "No phone service"

    internet = st.selectbox(
        "Internet Service",
        ["DSL", "Fiber optic", "No"]
    )

# 根据是否开通网络服务调整选项
if internet == "No":
    options = ["No internet service"]
else:
    options = ["No", "Yes"]

with col2:
    security = st.selectbox(
        "Online Security", options
    )

    backup = st.selectbox(
        "Online Backup", options
    )

    protection = st.selectbox(
        "Device Protection", options
    )

with col3:
    support = st.selectbox(
        "Tech Support", options
    )

    tv = st.selectbox(
        "Streaming TV", options
    )

    movies = st.selectbox(
        "Streaming Movies", options
    )

st.divider()

# ==============================
# 7. 合同与费用信息
# ==============================

st.subheader("💳 Contract and Billing")

col1, col2, col3 = st.columns(3)

with col1:
    contract = st.selectbox(
        "Contract",
        ["Month-to-month", "One year", "Two year"]
    )

    paperless = st.selectbox(
        "Paperless Billing",
        ["Yes", "No"]
    )

with col2:
    payment = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

with col3:
    monthly = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        value=70.0
    )

    total = st.number_input(
        "Total Charges ($)",
        min_value=0.0,
        value=840.0
    )

st.divider()

# ==============================
# 8. 组装客户数据
# ==============================

input_data = pd.DataFrame([{
    "gender": gender,
    "SeniorCitizen": 1 if senior == "Yes" else 0,
    "Partner": partner,
    "Dependents": dependents,
    "tenure": tenure,
    "PhoneService": phone,
    "MultipleLines": multiple,
    "InternetService": internet,
    "OnlineSecurity": security,
    "OnlineBackup": backup,
    "DeviceProtection": protection,
    "TechSupport": support,
    "StreamingTV": tv,
    "StreamingMovies": movies,
    "Contract": contract,
    "PaperlessBilling": paperless,
    "PaymentMethod": payment,
    "MonthlyCharges": monthly,
    "TotalCharges": total
}])

# ==============================
# 9. 开始预测
# ==============================

if st.button(
    "Predict Customer Churn",
    type="primary",
    use_container_width=True
):

    probability = model.predict_proba(
        input_data
    )[0, 1]

    st.subheader("Prediction Results")

    col1, col2 = st.columns(2)

    with col1:
        st.metric(
            "Churn Probability",
            f"{probability:.2%}"
        )

    with col2:
        st.metric(
            "Retention Probability",
            f"{1 - probability:.2%}"
        )

    st.progress(float(probability))

    # 风险等级判断
    if probability >= 0.7:
        st.error("🔴 High Churn Risk")

        st.write(
            "Consider prioritizing this customer "
            "for retention outreach."
        )

    elif probability >= 0.4:
        st.warning("🟡 Medium Churn Risk")

        st.write(
            "Consider monitoring customer satisfaction "
            "and service usage."
        )

    else:
        st.success("🟢 Low Churn Risk")

        st.write(
            "Continue providing regular customer support."
        )

    # 分类预测结果
    prediction = model.predict(input_data)[0]

    if prediction == 1:
        st.write("**Predicted Class:** Churn")
    else:
        st.write("**Predicted Class:** No Churn")

    st.caption(
        "Risk bands are illustrative. "
        "The classifier uses its default decision threshold."
    )