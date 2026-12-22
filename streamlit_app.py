from pathlib import Path
import streamlit as st
from cardiopulse import CardioPulse

st.set_page_config(page_title="CardioPulse Demo", page_icon="💓", layout="centered")

st.title("💓 CardioPulse")
st.caption(
    "Pure-NumPy tabular ML ensemble (histogram Random Forest, 2nd-order Gradient Boosting, "
    "L2 Logistic Regression, Platt Calibration) with native NaN routing and exact additive explanations."
)
st.warning(
    "Research & educational demo only — NOT a medical device and never for clinical diagnosis."
)


@st.cache_resource
def load_model():
    base = Path(__file__).resolve().parent
    for cand in (base / "hf_space" / "cardiopulse_heart.pkl", base / "cardiopulse_heart.pkl"):
        if cand.exists():
            return CardioPulse.load(cand)
    raise FileNotFoundError("cardiopulse_heart.pkl not found next to app or in hf_space/.")


def opt_number(label, key, min_v, max_v, default_v, step_v, is_float=False):
    missing = st.checkbox(f"{label}: Missing / Unknown", value=False, key=f"na_{key}")
    if missing:
        return None
    if is_float:
        return float(
            st.number_input(
                label,
                min_value=float(min_v),
                max_value=float(max_v),
                value=float(default_v),
                step=float(step_v),
                key=f"num_{key}",
            )
        )
    return float(
        st.number_input(
            label,
            min_value=int(min_v),
            max_value=int(max_v),
            value=int(default_v),
            step=int(step_v),
            key=f"num_{key}",
        )
    )


def opt_select(label, key, options):
    choice = st.selectbox(label, list(options.keys()), key=f"sel_{key}")
    return options[choice]


model = load_model()

st.subheader("Patient Inputs (leave unknown tests as Missing)")
c1, c2 = st.columns(2)

with c1:
    age = opt_number("Age (years)", "age", 18, 100, 54, 1)
    sex = opt_select("Sex", "sex", {"Male (1)": 1.0, "Female (0)": 0.0, "Missing": None})
    cp = opt_select(
        "Chest Pain Type (cp)",
        "cp",
        {
            "Asymptomatic (4)": 4.0,
            "Non-anginal pain (3)": 3.0,
            "Atypical angina (2)": 2.0,
            "Typical angina (1)": 1.0,
            "Missing": None,
        },
    )
    trestbps = opt_number("Resting BP (trestbps, mm Hg)", "trestbps", 70, 240, 130, 1)
    chol = opt_number("Cholesterol (chol, mg/dl)", "chol", 80, 650, 240, 1)
    fbs = opt_select("Fasting Blood Sugar > 120 (fbs)", "fbs", {"False (0)": 0.0, "True (1)": 1.0, "Missing": None})
    restecg = opt_select(
        "Resting ECG (restecg)",
        "restecg",
        {"Normal (0)": 0.0, "ST-T abnormality (1)": 1.0, "LV hypertrophy (2)": 2.0, "Missing": None},
    )

with c2:
    thalach = opt_number("Max Heart Rate (thalach)", "thalach", 50, 230, 150, 1)
    exang = opt_select("Exercise-Induced Angina (exang)", "exang", {"No (0)": 0.0, "Yes (1)": 1.0, "Missing": None})
    oldpeak = opt_number("ST Depression (oldpeak)", "oldpeak", -3.0, 8.0, 1.0, 0.1, is_float=True)
    slope = opt_select(
        "ST Slope (slope)",
        "slope",
        {"Upsloping (1)": 1.0, "Flat (2)": 2.0, "Downsloping (3)": 3.0, "Missing": None},
    )
    ca = opt_select(
        "Major Vessels (ca)",
        "ca",
        {"Missing": None, "0": 0.0, "1": 1.0, "2": 2.0, "3": 3.0},
    )
    thal = opt_select(
        "Thalassemia (thal)",
        "thal",
        {"Missing": None, "Normal (3)": 3.0, "Fixed defect (6)": 6.0, "Reversible defect (7)": 7.0},
    )

if st.button("Analyze & Explain", type="primary", use_container_width=True):
    row = {
        "age": age,
        "sex": sex,
        "cp": cp,
        "trestbps": trestbps,
        "chol": chol,
        "fbs": fbs,
        "restecg": restecg,
        "thalach": thalach,
        "exang": exang,
        "oldpeak": oldpeak,
        "slope": slope,
        "ca": ca,
        "thal": thal,
    }
    res = model.explain_patient(row)
    risk = res.get("risk_percent", "N/A")
    try:
        st.metric("Estimated Risk", f"{float(risk):.1f}%")
    except (TypeError, ValueError):
        st.metric("Estimated Risk", str(risk))

    st.subheader("Top Exact Additive Factors")
    factors = res.get("top_factors", [])
    if not factors:
        st.write(res)
    else:
        for item in factors[:8]:
            if isinstance(item, dict):
                st.write(item)
            elif isinstance(item, (list, tuple)):
                st.write(" — ".join(str(x) for x in item))
            else:
                st.write(str(item))

st.divider()
st.markdown(
    "**Install:** `pip install cardiopulse` · "
    "[PyPI](https://pypi.org/project/cardiopulse/) · "
    "[GitHub](https://github.com/FardinAnnoy27/CardioPulse)"
)
