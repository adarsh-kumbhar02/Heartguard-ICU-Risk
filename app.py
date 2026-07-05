"""
Heart Failure Risk Prediction System
Streamlit Web Application for ICU Patients & Families
"""

import os
import pickle

import numpy as np
import streamlit as st

# ─────────────────────────────────────────────
# Page Config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="HeartGuard – ICU Risk Predictor",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# Custom CSS – Clean Medical Dark Theme
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Background */
.stApp {
    background: linear-gradient(135deg, #0a0f1e 0%, #0d1628 50%, #0a1525 100%);
    color: #e2e8f0;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #0d1a2e 0%, #0a1520 100%);
    border-right: 1px solid rgba(56, 189, 248, 0.15);
}
[data-testid="stSidebar"] .stMarkdown h2,
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #38bdf8;
    font-size: 0.8rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    font-weight: 600;
}

/* Header card */
.hero-card {
    background: linear-gradient(135deg, #0f2744 0%, #1a3a5c 100%);
    border: 1px solid rgba(56, 189, 248, 0.3);
    border-radius: 16px;
    padding: 2rem 2.5rem;
    margin-bottom: 2rem;
    position: relative;
    overflow: hidden;
}
.hero-card::before {
    content: '';
    position: absolute;
    top: -50%;
    right: -10%;
    width: 300px;
    height: 300px;
    background: radial-gradient(circle, rgba(56,189,248,0.08) 0%, transparent 70%);
    pointer-events: none;
}
.hero-title {
    font-size: 2rem;
    font-weight: 700;
    color: #f0f9ff;
    margin: 0;
    letter-spacing: -0.5px;
}
.hero-subtitle {
    color: #94a3b8;
    margin-top: 0.4rem;
    font-size: 0.95rem;
}
.hero-badge {
    display: inline-block;
    background: rgba(56,189,248,0.15);
    border: 1px solid rgba(56,189,248,0.4);
    color: #38bdf8;
    padding: 0.2rem 0.75rem;
    border-radius: 20px;
    font-size: 0.75rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    margin-bottom: 0.75rem;
}

/* Risk Cards */
.risk-card {
    border-radius: 14px;
    padding: 1.5rem;
    margin: 0.5rem 0;
    border: 1px solid;
    position: relative;
    overflow: hidden;
}
.risk-high {
    background: linear-gradient(135deg, #2d0f0f 0%, #3d1515 100%);
    border-color: rgba(239, 68, 68, 0.4);
}
.risk-medium {
    background: linear-gradient(135deg, #2d1f0a 0%, #3d2a0f 100%);
    border-color: rgba(245, 158, 11, 0.4);
}
.risk-low {
    background: linear-gradient(135deg, #0a2d1a 0%, #0f3d22 100%);
    border-color: rgba(34, 197, 94, 0.4);
}
.risk-value-high { color: #f87171; font-size: 2.5rem; font-weight: 700; }
.risk-value-medium { color: #fbbf24; font-size: 2.5rem; font-weight: 700; }
.risk-value-low { color: #4ade80; font-size: 2.5rem; font-weight: 700; }
.risk-label { color: #94a3b8; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.1em; font-weight: 600; margin-bottom: 0.25rem; }

/* Section cards */
.section-card {
    background: rgba(15, 30, 55, 0.6);
    border: 1px solid rgba(56, 189, 248, 0.12);
    border-radius: 14px;
    padding: 1.5rem;
    margin: 1rem 0;
    backdrop-filter: blur(10px);
}
.section-header {
    font-size: 0.8rem;
    font-weight: 600;
    letter-spacing: 0.1em;
    text-transform: uppercase;
    color: #38bdf8;
    margin-bottom: 1rem;
    display: flex;
    align-items: center;
    gap: 0.5rem;
}

/* Recommendation items */
.rec-item {
    display: flex;
    align-items: flex-start;
    gap: 0.75rem;
    padding: 0.6rem 0;
    border-bottom: 1px solid rgba(255,255,255,0.05);
    font-size: 0.9rem;
    color: #cbd5e1;
    line-height: 1.5;
}
.rec-item:last-child { border-bottom: none; }
.rec-dot {
    width: 6px;
    height: 6px;
    border-radius: 50%;
    margin-top: 7px;
    flex-shrink: 0;
}
.dot-red { background: #f87171; }
.dot-amber { background: #fbbf24; }
.dot-green { background: #4ade80; }
.dot-blue { background: #60a5fa; }

/* Progress bar */
.progress-wrap {
    background: rgba(255,255,255,0.06);
    border-radius: 999px;
    height: 10px;
    overflow: hidden;
    margin: 0.4rem 0 1rem 0;
}
.progress-fill-high { background: linear-gradient(90deg, #dc2626, #f87171); border-radius: 999px; height: 100%; }
.progress-fill-medium { background: linear-gradient(90deg, #d97706, #fbbf24); border-radius: 999px; height: 100%; }
.progress-fill-low { background: linear-gradient(90deg, #16a34a, #4ade80); border-radius: 999px; height: 100%; }

/* Metric highlight */
.metric-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 0.75rem;
    margin-top: 0.75rem;
}
.metric-item {
    background: rgba(255,255,255,0.04);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    border: 1px solid rgba(255,255,255,0.06);
}
.metric-num { font-size: 1.4rem; font-weight: 700; color: #f0f9ff; font-family: 'DM Mono', monospace; }
.metric-lbl { font-size: 0.72rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.08em; margin-top: 0.1rem; }

/* Buttons */
.stButton > button {
    background: linear-gradient(135deg, #0369a1, #0284c7) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    padding: 0.6rem 1.5rem !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.02em !important;
    transition: all 0.2s !important;
    box-shadow: 0 4px 15px rgba(3, 105, 161, 0.3) !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #0284c7, #0ea5e9) !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(3, 105, 161, 0.4) !important;
}

/* Sliders & inputs */
.stSlider > div > div > div { color: #38bdf8 !important; }
[data-testid="stNumberInput"] input, [data-testid="stSelectbox"] div {
    background: rgba(255,255,255,0.04) !important;
    border-color: rgba(56,189,248,0.2) !important;
    color: #e2e8f0 !important;
    border-radius: 8px !important;
}

/* Warning / info boxes */
.disclaimer-box {
    background: rgba(245, 158, 11, 0.08);
    border-left: 3px solid #fbbf24;
    border-radius: 0 8px 8px 0;
    padding: 0.75rem 1rem;
    font-size: 0.82rem;
    color: #fbbf24;
    margin-top: 1.5rem;
}
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Model Loading (with fallback demo mode)
# ─────────────────────────────────────────────
# BUGFIX: paths were relative to the process's current working directory,
# so the app broke whenever Streamlit was launched from anywhere other than
# the project root. Resolve paths relative to this file instead.
MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")

# Default feature order, used only if models/features.pkl is unavailable.
DEFAULT_FEATURE_ORDER = [
    'age', 'sex', 'ejection_fraction', 'serum_creatinine',
    'serum_sodium', 'platelets', 'creatinine_phosphokinase',
    'anaemia', 'diabetes', 'high_blood_pressure', 'smoking', 'time'
]


@st.cache_resource
def load_models():
    """Load trained models. Falls back to demo mode on ANY loading failure
    (missing files, corrupted pickle, version mismatch, etc.) instead of
    crashing the app."""
    try:
        with open(os.path.join(MODEL_DIR, "random_forest.pkl"), "rb") as f:
            rf = pickle.load(f)
        with open(os.path.join(MODEL_DIR, "logistic_regression.pkl"), "rb") as f:
            lr = pickle.load(f)
        with open(os.path.join(MODEL_DIR, "scaler.pkl"), "rb") as f:
            scaler = pickle.load(f)
        with open(os.path.join(MODEL_DIR, "features.pkl"), "rb") as f:
            feature_order = pickle.load(f)
        return rf, lr, scaler, feature_order, True, None
    except Exception as e:
        # BUGFIX: originally only caught FileNotFoundError, so a corrupted
        # pickle or sklearn version mismatch would crash the whole app.
        return None, None, None, DEFAULT_FEATURE_ORDER, False, str(e)


rf_model, lr_model, scaler, feature_order, models_loaded, load_error = load_models()


# ─────────────────────────────────────────────
# Prediction Logic
# ─────────────────────────────────────────────
def _positive_class_index(model) -> int:
    """Find the column index of the positive class (1) in predict_proba
    output. BUGFIX: original code assumed index 1 always corresponds to
    class 1, which silently breaks if classes_ is ordered differently."""
    classes = list(getattr(model, "classes_", [0, 1]))
    return classes.index(1) if 1 in classes else -1


def predict_risk(patient_data: dict, use_rf: bool = True):
    """Returns (mortality_prob, icu_prob, risk_level)."""
    if not models_loaded:
        # Demo mode: simple heuristic formula
        ef = patient_data.get('ejection_fraction', 35)
        age = patient_data.get('age', 65)
        cr = patient_data.get('serum_creatinine', 1.2)
        na = patient_data.get('serum_sodium', 136)

        score = (
            0.03 * max(0, age - 40)
            - 0.04 * max(0, ef - 20)
            + 0.15 * cr
            - 0.02 * max(0, na - 120)
            + 0.1 * patient_data.get('anaemia', 0)
            + 0.08 * patient_data.get('diabetes', 0)
            + 0.12 * patient_data.get('high_blood_pressure', 0)
            + 0.09 * patient_data.get('smoking', 0)
        )
        mortality_prob = min(max(score / 3.0, 0.05), 0.97)
    else:
        # BUGFIX: use the feature order saved with the model (features.pkl)
        # instead of a hardcoded list that may not match training order.
        X = np.array([[patient_data.get(f, 0) for f in feature_order]])

        if use_rf:
            idx = _positive_class_index(rf_model)
            mortality_prob = float(rf_model.predict_proba(X)[0][idx])
        else:
            X_scaled = scaler.transform(X)
            idx = _positive_class_index(lr_model)
            mortality_prob = float(lr_model.predict_proba(X_scaled)[0][idx])

    # ICU probability correlated with mortality
    icu_prob = min(mortality_prob * 1.3, 0.99)

    if mortality_prob >= 0.60:
        risk_level = "High"
    elif mortality_prob >= 0.35:
        risk_level = "Medium"
    else:
        risk_level = "Low"

    return mortality_prob, icu_prob, risk_level


def get_recommendations(patient_data: dict, risk_level: str):
    """Generate personalized recommendations."""
    recs = {"medical": [], "lifestyle": [], "insights": []}

    ef = patient_data.get('ejection_fraction', 35)
    cr = patient_data.get('serum_creatinine', 1.2)
    na = patient_data.get('serum_sodium', 136)
    age = patient_data.get('age', 65)
    sex = patient_data.get('sex', 1)

    # Medical
    if patient_data.get('high_blood_pressure'):
        recs["medical"].append("Monitor blood pressure daily – target below 130/80 mmHg")
    if patient_data.get('anaemia'):
        recs["medical"].append("Evaluate iron levels; consider iron supplementation with doctor guidance")
    if patient_data.get('diabetes'):
        recs["medical"].append("Maintain blood glucose below 140 mg/dL; check HbA1c regularly")
    if patient_data.get('smoking'):
        recs["medical"].append("Quit smoking immediately – it doubles cardiac event risk")
    if ef < 30:
        recs["medical"].append("Ejection fraction critically low – consult cardiologist urgently")
    elif ef < 45:
        recs["medical"].append("Reduced ejection fraction detected – schedule echocardiogram follow-up")
    if cr > 1.5:
        recs["medical"].append("Elevated creatinine – monitor kidney function; restrict nephrotoxic drugs")
    if na < 135:
        recs["medical"].append("Low serum sodium – avoid excessive fluid intake; discuss with physician")
    if risk_level == "High":
        recs["medical"].append("High-risk profile: Consider consultation with a heart failure specialist")
    recs["medical"].append("Reduce sodium intake to below 2,000 mg/day to decrease fluid retention")

    # Lifestyle
    if risk_level == "High":
        recs["lifestyle"].append("Rest adequately – avoid strenuous physical activity until cleared by doctor")
        recs["lifestyle"].append("Follow a strict low-sodium, low-fat heart-healthy diet")
        recs["lifestyle"].append("Weigh yourself daily; report >2 kg gain in 3 days to your care team")
    elif risk_level == "Medium":
        recs["lifestyle"].append("Walk 20–30 minutes daily at a comfortable pace")
        recs["lifestyle"].append("Practice mindfulness or yoga to reduce cardiac stress")
        recs["lifestyle"].append("Follow a Mediterranean-style diet rich in omega-3 fatty acids")
    else:
        recs["lifestyle"].append("Engage in moderate aerobic exercise (30 min, 5×/week)")
        recs["lifestyle"].append("Maintain a heart-healthy diet with fruits, vegetables, and whole grains")
        recs["lifestyle"].append("Stay well-hydrated with water and herbal teas; limit caffeine and alcohol")
    recs["lifestyle"].append("Avoid alcohol – it weakens heart muscle and interacts with medications")
    recs["lifestyle"].append("Track symptoms daily: shortness of breath, swelling, fatigue, chest discomfort")

    # Insights
    if sex == 1:  # Male
        recs["insights"].append("Males show statistically higher cardiac risk – adhere strictly to lifestyle modifications")
    else:
        recs["insights"].append("Post-menopausal women face elevated cardiac risk – discuss hormonal factors with your doctor")
    if age >= 65:
        recs["insights"].append("Age is a key risk factor – frequent monitoring and regular specialist visits are essential")
    if ef < 40:
        recs["insights"].append("Low ejection fraction reduces heart's pumping efficiency; medications like ACE inhibitors may help")
    if patient_data.get('smoking'):
        recs["insights"].append("Smoking compounds cardiac risk significantly – cessation programs meaningfully improve prognosis")
    recs["insights"].append("Family members should learn CPR and keep emergency contacts readily accessible")

    return recs


# ─────────────────────────────────────────────
# Sidebar – Patient Input Form
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🫀 HeartGuard")
    st.markdown("#### Patient Information")
    st.markdown("---")

    st.markdown("##### 👤 Demographics")
    age = st.slider("Age (years)", 18, 95, 65)
    sex = st.selectbox("Biological Sex", ["Female", "Male"])
    sex_val = 1 if sex == "Male" else 0

    st.markdown("##### 🔬 Clinical Measurements")
    ejection_fraction = st.slider("Ejection Fraction (%)", 10, 80, 38,
        help="Percentage of blood pumped out each heartbeat. Normal: 55–70%")
    serum_creatinine = st.number_input("Serum Creatinine (mg/dL)", 0.5, 9.0, 1.1, 0.1,
        help="Kidney function marker. Normal: 0.7–1.3 mg/dL")
    serum_sodium = st.slider("Serum Sodium (mEq/L)", 113, 148, 137,
        help="Electrolyte balance. Normal: 135–145 mEq/L")
    platelets_kilo = st.number_input("Platelets (kiloplatelets/mL)", 25, 850, 262,
        help="Normal range: 150–400 kiloplatelets/mL")
    platelets = platelets_kilo * 1000  # convert to platelets/mL for the model
    cpk = st.number_input("CPK Enzyme Level (mcg/L)", 23, 7861, 580,
        help="Creatinine phosphokinase – marker of cardiac/muscle damage")

    st.markdown("##### ⚕️ Medical History")
    anaemia = st.checkbox("Anaemia (low red blood cells)")
    diabetes = st.checkbox("Diabetes")
    high_bp = st.checkbox("High Blood Pressure")
    smoking = st.checkbox("Current Smoker")

    st.markdown("##### 📅 Follow-up Period")
    follow_up = st.slider("Days since diagnosis / follow-up", 4, 285, 120)

    st.markdown("##### 🤖 Model Selection")
    model_choice = st.radio("Prediction Model", ["Random Forest", "Logistic Regression"],
        help="Random Forest is generally more accurate", disabled=not models_loaded)

    st.markdown("---")
    predict_clicked = st.button("🔍 Predict Risk", use_container_width=True)

    if not models_loaded:
        st.markdown(f"""
        <div style='background:rgba(245,158,11,0.1);border-radius:8px;padding:0.75rem;margin-top:0.5rem;font-size:0.78rem;color:#fbbf24'>
        ⚠️ Demo Mode – place trained model files in <code>{MODEL_DIR}</code> to enable real ML predictions.
        {f"<br><br><span style='color:#94a3b8'>Details: {load_error}</span>" if load_error else ""}
        </div>
        """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Session State
# ─────────────────────────────────────────────
# BUGFIX: previously results only showed on the exact rerun where the button
# was clicked; any later widget interaction (even unrelated ones) made the
# results vanish because `predict_btn` reset to False. Persist the last
# prediction in session_state so it stays visible until a new prediction
# is explicitly requested.
if "last_result" not in st.session_state:
    st.session_state.last_result = None

if predict_clicked:
    patient_data = {
        'age': age,
        'sex': sex_val,
        'ejection_fraction': ejection_fraction,
        'serum_creatinine': serum_creatinine,
        'serum_sodium': serum_sodium,
        'platelets': platelets,
        'creatinine_phosphokinase': cpk,
        'anaemia': int(anaemia),
        'diabetes': int(diabetes),
        'high_blood_pressure': int(high_bp),
        'smoking': int(smoking),
        'time': follow_up
    }
    use_rf = (model_choice == "Random Forest")
    mortality_prob, icu_prob, risk_level = predict_risk(patient_data, use_rf)
    recs = get_recommendations(patient_data, risk_level)
    st.session_state.last_result = {
        "patient_data": patient_data,
        "model_choice": model_choice,
        "mortality_prob": mortality_prob,
        "icu_prob": icu_prob,
        "risk_level": risk_level,
        "recs": recs,
    }


# ─────────────────────────────────────────────
# Main Content
# ─────────────────────────────────────────────

# Hero Header
st.markdown("""
<div class="hero-card">
    <div class="hero-badge">ICU Heart Failure Risk System</div>
    <div class="hero-title">🫀 HeartGuard</div>
    <div class="hero-subtitle">AI-powered mortality & ICU risk prediction for heart failure patients and their families</div>
</div>
""", unsafe_allow_html=True)


if st.session_state.last_result is None:
    # Landing state
    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("""
        <div class="section-card" style="text-align:center;padding:2rem">
            <div style="font-size:2.5rem">🧠</div>
            <div style="font-weight:600;color:#f0f9ff;margin:0.5rem 0">Mortality Risk</div>
            <div style="color:#64748b;font-size:0.88rem">ML-based probability of cardiac mortality using clinical biomarkers</div>
        </div>
        """, unsafe_allow_html=True)
    with col2:
        st.markdown("""
        <div class="section-card" style="text-align:center;padding:2rem">
            <div style="font-size:2.5rem">🏥</div>
            <div style="font-weight:600;color:#f0f9ff;margin:0.5rem 0">ICU Classification</div>
            <div style="color:#64748b;font-size:0.88rem">Low / Medium / High risk stratification with actionable thresholds</div>
        </div>
        """, unsafe_allow_html=True)
    with col3:
        st.markdown("""
        <div class="section-card" style="text-align:center;padding:2rem">
            <div style="font-size:2.5rem">📋</div>
            <div style="font-weight:600;color:#f0f9ff;margin:0.5rem 0">Personalized Guidance</div>
            <div style="color:#64748b;font-size:0.88rem">Tailored medical & lifestyle recommendations for patients & families</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div class="section-card" style="margin-top:1rem">
        <div class="section-header">📖 How to Use</div>
        <div style="color:#94a3b8;font-size:0.9rem;line-height:1.8">
        1. Fill in patient details in the <strong style="color:#38bdf8">sidebar panel</strong> on the left<br>
        2. Enter clinical measurements from recent lab reports<br>
        3. Check relevant medical history boxes<br>
        4. Click <strong style="color:#38bdf8">Predict Risk</strong> to generate the assessment<br>
        5. Review risk scores, recommendations, and lifestyle guidance
        </div>
    </div>
    """, unsafe_allow_html=True)

else:
    result = st.session_state.last_result
    patient_data = result["patient_data"]
    model_choice_display = result["model_choice"]
    mortality_prob = result["mortality_prob"]
    icu_prob = result["icu_prob"]
    risk_level = result["risk_level"]
    recs = result["recs"]

    risk_css = risk_level.lower()
    risk_color = {"High": "#f87171", "Medium": "#fbbf24", "Low": "#4ade80"}[risk_level]
    risk_emoji = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}[risk_level]

    # ── Risk Summary Row
    st.markdown("### 📊 Risk Assessment Results")

    col1, col2, col3 = st.columns([1, 1, 1])

    with col1:
        st.markdown(f"""
        <div class="risk-card risk-{risk_css}">
            <div class="risk-label">🧠 Mortality Risk</div>
            <div class="risk-value-{risk_css}">{mortality_prob*100:.0f}%</div>
            <div class="progress-wrap"><div class="progress-fill-{risk_css}" style="width:{mortality_prob*100:.0f}%"></div></div>
            <div style="color:#94a3b8;font-size:0.82rem">Predicted by {model_choice_display}</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown(f"""
        <div class="risk-card risk-{risk_css}">
            <div class="risk-label">🏥 ICU Admission Risk</div>
            <div class="risk-value-{risk_css}">{icu_prob*100:.0f}%</div>
            <div class="progress-wrap"><div class="progress-fill-{risk_css}" style="width:{icu_prob*100:.0f}%"></div></div>
            <div style="color:#94a3b8;font-size:0.82rem">Estimated probability</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown(f"""
        <div class="risk-card risk-{risk_css}">
            <div class="risk-label">⚠️ Risk Classification</div>
            <div style="font-size:3rem;margin:0.3rem 0">{risk_emoji}</div>
            <div style="font-size:1.8rem;font-weight:700;color:{risk_color}">{risk_level} Risk</div>
            <div style="color:#94a3b8;font-size:0.82rem;margin-top:0.4rem">Immediate action {"required" if risk_level=="High" else "advised" if risk_level=="Medium" else "minimal"}</div>
        </div>
        """, unsafe_allow_html=True)

    # ── Key Biomarkers
    ef_display = patient_data['ejection_fraction']
    cr_display = patient_data['serum_creatinine']
    na_display = patient_data['serum_sodium']
    age_display = patient_data['age']
    sex_display = "Male" if patient_data['sex'] == 1 else "Female"
    smoker_display = bool(patient_data['smoking'])

    st.markdown(f"""
    <div class="section-card">
        <div class="section-header">🔬 Key Biomarkers Summary</div>
        <div class="metric-grid">
            <div class="metric-item">
                <div class="metric-num">{ef_display}%</div>
                <div class="metric-lbl">Ejection Fraction {"⚠️ Low" if ef_display<40 else "✅ Normal"}</div>
            </div>
            <div class="metric-item">
                <div class="metric-num">{cr_display}</div>
                <div class="metric-lbl">Creatinine (mg/dL) {"⚠️ High" if cr_display>1.5 else "✅ OK"}</div>
            </div>
            <div class="metric-item">
                <div class="metric-num">{na_display}</div>
                <div class="metric-lbl">Sodium (mEq/L) {"⚠️ Low" if na_display<135 else "✅ Normal"}</div>
            </div>
            <div class="metric-item">
                <div class="metric-num">{age_display}y</div>
                <div class="metric-lbl">Age · {sex_display} · {"🚬 Smoker" if smoker_display else "🚭 Non-smoker"}</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Three columns: Medical / Insights / Lifestyle
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        rec_html = "".join([f'<div class="rec-item"><div class="rec-dot dot-red"></div><span>{r}</span></div>' for r in recs["medical"]])
        st.markdown(f"""
        <div class="section-card">
            <div class="section-header">📋 Medical Recommendations</div>
            {rec_html}
        </div>
        """, unsafe_allow_html=True)

    with col_b:
        ins_html = "".join([f'<div class="rec-item"><div class="rec-dot dot-blue"></div><span>{r}</span></div>' for r in recs["insights"]])
        st.markdown(f"""
        <div class="section-card">
            <div class="section-header">👤 Personalized Insights</div>
            {ins_html}
        </div>
        """, unsafe_allow_html=True)

    with col_c:
        life_html = "".join([f'<div class="rec-item"><div class="rec-dot dot-green"></div><span>{r}</span></div>' for r in recs["lifestyle"]])
        st.markdown(f"""
        <div class="section-card">
            <div class="section-header">🌿 Lifestyle Suggestions</div>
            {life_html}
        </div>
        """, unsafe_allow_html=True)

    # ── Action Banner for High Risk
    if risk_level == "High":
        st.markdown("""
        <div style="background:linear-gradient(135deg,#450a0a,#5c1010);border:1px solid rgba(239,68,68,0.5);border-radius:12px;padding:1.25rem 1.5rem;margin-top:0.5rem;display:flex;align-items:center;gap:1rem">
            <div style="font-size:2rem">🚨</div>
            <div>
                <div style="font-weight:700;color:#f87171;font-size:1rem">Urgent Clinical Attention Required</div>
                <div style="color:#fca5a5;font-size:0.85rem;margin-top:0.2rem">This patient profile indicates HIGH mortality risk. Please contact your cardiologist or emergency services immediately. Do not delay medical consultation.</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

    # ── Disclaimer
    st.markdown("""
    <div class="disclaimer-box">
        ⚠️ <strong>Medical Disclaimer:</strong> This tool is designed for informational and educational purposes only.
        It does not constitute medical advice, diagnosis, or treatment. Always consult a qualified healthcare professional
        before making any medical decisions. In case of emergency, call your local emergency number immediately.
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown("""
<div style="text-align:center;color:#334155;font-size:0.78rem;margin-top:3rem;padding:1rem 0;border-top:1px solid rgba(255,255,255,0.04)">
    HeartGuard ICU Risk Predictor · Built with Random Forest & Logistic Regression · For Educational Use Only
</div>
""", unsafe_allow_html=True)