from pathlib import Path
import streamlit as st
from cardiopulse import CardioPulse

st.set_page_config(page_title="CardioPulse Demo", page_icon="💓", layout="centered")

st.title("💓 CardioPulse v1.1.0")
st.caption(
    "Pure-NumPy tabular ML ensemble (histogram Random Forest, 2nd-order Gradient Boosting, "
    "L2 Logistic Regression, Platt/Isotonic Calibration) with native NaN routing, safe .npz loading, "
    "and exact additive explanations."
)
st.warning(
    "Research & educational demo only — NOT a medical device and never for clinical diagnosis."
)


@st.cache_resource
def load_model():
    base = Path(__file__).resolve().parent
    for cand in (base / "hf_space" / "cardiopulse_heart.npz", base / "cardiopulse_heart.npz"):
        if cand.exists():
            return CardioPulse.load(cand, allow_pickle=False)
    for cand in (base / "hf_space" / "cardiopulse_heart.pkl", base / "cardiopulse_heart.pkl"):
        if cand.exists():
            return CardioPulse.load(cand, allow_pickle=True)
    raise FileNotFoundError("cardiopulse_heart.npz not found next to app or in hf_space/.")


def opt_number(label, key, min_v, max_v, default_v, step_v, is_float=False):
    is_na = bool(st.session_state.get(f"na_{key}", False))
    if is_float:
        val = float(
            st.number_input(
                label, min_value=float(min_v), max_value=float(max_v),
                value=float(default_v), step=float(step_v),
                disabled=is_na, key=f"num_{key}",
            )
        )
    else:
        val = float(
            st.number_input(
                label, min_value=int(min_v), max_value=int(max_v),
                value=int(default_v), step=int(step_v),
                disabled=is_na, key=f"num_{key}",
            )
        )
    missing = st.checkbox("Missing", value=False, key=f"na_{key}")
    return None if missing else val


def opt_select(label, key, options):
    return options[st.selectbox(label, list(options.keys()), key=f"sel_{key}")]


model = load_model()

st.subheader("Patient Inputs (leave unknown tests as Missing)")

st.markdown("**Numeric Measurements**")
r1_c1, r1_c2, r1_c3 = st.columns(3)
with r1_c1:
    age = opt_number("Age (years)", "age", 18, 100, 54, 1)
with r1_c2:
    trestbps = opt_number("Resting BP (mm Hg)", "trestbps", 70, 240, 130, 1)
with r1_c3:
    chol = opt_number("Cholesterol (mg/dl)", "chol", 80, 650, 240, 1)

r2_c1, r2_c2 = st.columns(2)
with r2_c1:
    thalach = opt_number("Max Heart Rate (thalach)", "thalach", 50, 230, 150, 1)
with r2_c2:
    oldpeak = opt_number("ST Depression (oldpeak)", "oldpeak", -3.0, 8.0, 1.0, 0.1, is_float=True)

st.markdown("**Clinical / Categorical Findings**")
r3_c1, r3_c2 = st.columns(2)
with r3_c1:
    sex = opt_select("Sex", "sex", {"Male (1)": 1.0, "Female (0)": 0.0, "Missing": None})
with r3_c2:
    cp = opt_select(
        "Chest Pain Type (cp)", "cp",
        {"Asymptomatic (4)": 4.0, "Non-anginal pain (3)": 3.0, "Atypical angina (2)": 2.0, "Typical angina (1)": 1.0, "Missing": None},
    )

r4_c1, r4_c2 = st.columns(2)
with r4_c1:
    fbs = opt_select("Fasting Blood Sugar > 120 (fbs)", "fbs", {"False (0)": 0.0, "True (1)": 1.0, "Missing": None})
with r4_c2:
    restecg = opt_select(
        "Resting ECG (restecg)", "restecg",
        {"Normal (0)": 0.0, "ST-T abnormality (1)": 1.0, "LV hypertrophy (2)": 2.0, "Missing": None},
    )

r5_c1, r5_c2 = st.columns(2)
with r5_c1:
    exang = opt_select("Exercise-Induced Angina (exang)", "exang", {"No (0)": 0.0, "Yes (1)": 1.0, "Missing": None})
with r5_c2:
    slope = opt_select(
        "ST Slope (slope)", "slope",
        {"Upsloping (1)": 1.0, "Flat (2)": 2.0, "Downsloping (3)": 3.0, "Missing": None},
    )

r6_c1, r6_c2 = st.columns(2)
with r6_c1:
    ca = opt_select("Major Vessels (ca)", "ca", {"Missing": None, "0": 0.0, "1": 1.0, "2": 2.0, "3": 3.0})
with r6_c2:
    thal = opt_select(
        "Thalassemia (thal)", "thal",
        {"Missing": None, "Normal (3)": 3.0, "Fixed defect (6)": 6.0, "Reversible defect (7)": 7.0},
    )

if st.button("Analyze & Explain", type="primary", use_container_width=True):
    row = {
        "age": age, "sex": sex, "cp": cp, "trestbps": trestbps, "chol": chol,
        "fbs": fbs, "restecg": restecg, "thalach": thalach, "exang": exang,
        "oldpeak": oldpeak, "slope": slope, "ca": ca, "thal": thal,
    }
    res = model.explain_patient(row, top_k=10)
    m1, m2, m3 = st.columns(3)
    m1.metric("Estimated Risk", f"{res['risk_percent']:.1f}%")
    m2.metric("Baseline Cohort Risk", f"{res['baseline_percent']:.1f}%")
    m3.metric("Missingness Routing Impact", f"{res['missing_impact_pct']:+.2f}%")

    st.subheader("Top Exact Additive Factors")
    rows = []
    for item in res["top_factors"]:
        val_str = "Missing (native NaN)" if item["is_missing"] else f"{item['value']:.2f}"
        rows.append({
            "Feature": item["feature"],
            "Value": val_str,
            "Impact (%)": f"{item['impact_pct']:+.2f}%",
        })
    st.table(rows)

st.divider()
st.markdown(
    "**Install:** `pip install -U cardiopulse` · "
    "[PyPI](https://pypi.org/project/cardiopulse/) · "
    "[GitHub](https://github.com/FardinAnnoy27/CardioPulse)"
)
