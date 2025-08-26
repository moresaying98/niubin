import streamlit as st
import joblib
import numpy as np
import matplotlib.pyplot as plt

# Load the trained LightGBM model
model = joblib.load('lgb.pkl')

# 页面标题
st.title("Brucellosis Chronicity Predictor")  

# Sidebar for input options
st.sidebar.header("Input Patient Data")  

# 输入特征
TG = st.sidebar.number_input("Triglycerides (TG):", min_value=0.0, max_value=1000.0, value=150.0, step=0.1)
ALT = st.sidebar.number_input("Alanine Aminotransferase (ALT):", min_value=0.0, max_value=200.0, value=35.0, step=0.1)
HDL_C = st.sidebar.number_input("HDL-C:", min_value=20.0, max_value=150.0, value=50.0, step=0.1)
Eosinophil = st.sidebar.number_input("Eosinophil Count:", min_value=0.0, max_value=500.0, value=80.0, step=0.1)
Ures = st.sidebar.number_input("Urea (Ures):", min_value=10.0, max_value=200.0, value=50.0, step=0.1)
PA = st.sidebar.number_input("Prothrombin Activity (PA):", min_value=40.0, max_value=150.0, value=100.0, step=0.1)
RDW_SD = st.sidebar.number_input("RDW-SD:", min_value=30.0, max_value=70.0, value=40.0, step=0.1)
D_D = st.sidebar.number_input("D-Dimer:", min_value=0.0, max_value=10.0, value=0.5, step=0.1)
APTT = st.sidebar.number_input("APTT:", min_value=20.0, max_value=100.0, value=30.0, step=0.1)
GLB = st.sidebar.number_input("Globulin (GLB):", min_value=10.0, max_value=50.0, value=20.0, step=0.1)
CCP = st.sidebar.number_input("Anti-CCP:", min_value=0.0, max_value=500.0, value=50.0, step=0.1)
AST = st.sidebar.number_input("AST:", min_value=0.0, max_value=200.0, value=35.0, step=0.1)
ALB = st.sidebar.number_input("Albumin (ALB):", min_value=20.0, max_value=70.0, value=45.0, step=0.1)
UA = st.sidebar.number_input("Uric Acid (UA):", min_value=1.0, max_value=15.0, value=5.0, step=0.1)
LCL_C = st.sidebar.number_input("LDL-C:", min_value=20.0, max_value=200.0, value=100.0, step=0.1)

Arthralgia_options = {
    1: 'No joint pain (0)',
    2: 'Single joint pain (1)',
    3: 'Multi-joint pain (2)',
}
Arthralgia = st.sidebar.selectbox("Arthralgia:", options=list(Arthralgia_options.keys()),
                                  format_func=lambda x: Arthralgia_options[x])
Arthralgia = Arthralgia - 1  # 转为 0/1/2

P_LCR = st.sidebar.number_input("P-LCR:", min_value=10.0, max_value=100.0, value=30.0, step=0.1)
WBC = st.sidebar.number_input("WBC:", min_value=1.0, max_value=50.0, value=6.0, step=0.1)

# 收集特征
feature_values = [TG, ALT, HDL_C, Eosinophil, Ures, PA, RDW_SD, D_D,
                  APTT, GLB, CCP, AST, ALB, UA, LCL_C, Arthralgia,
                  P_LCR, WBC]
features = np.array([feature_values])  # shape (1, n_features)

# 按钮预测
if st.button("Make Prediction"):
    predicted_class = model.predict(features)[0]
    predicted_proba = model.predict_proba(features)[0]

    st.subheader("Prediction Results")
    st.write(f"**Predicted Class:** {predicted_class}")
    st.write(f"**Prediction Probabilities:** {predicted_proba}")

    probability = predicted_proba[predicted_class] * 100
    if predicted_class == 1:
        advice = f"High risk of chronic Brucellosis ({probability:.1f}%). Please seek medical consultation."
    else:
        advice = f"Low risk of chronic Brucellosis ({probability:.1f}%). Maintain healthy lifestyle."
    st.write(advice)

    # 可视化概率
    sample_prob = {'Class_0': predicted_proba[0], 'Class_1': predicted_proba[1]}
    fig, ax = plt.subplots(figsize=(10,3))
    ax.barh(['Not Sick','Sick'], [sample_prob['Class_0'], sample_prob['Class_1']], 
            color=['#512b58','#fe346e'])
    ax.set_title("Prediction Probability", fontsize=20, fontweight='bold')
    ax.set_xlabel("Probability", fontsize=14, fontweight='bold')
    ax.set_ylabel("Classes", fontsize=14, fontweight='bold')
    for i, v in enumerate([sample_prob['Class_0'], sample_prob['Class_1']]):
        ax.text(v + 0.01, i, f"{v:.2f}", va='center', fontsize=14, fontweight='bold')
    st.pyplot(fig)
