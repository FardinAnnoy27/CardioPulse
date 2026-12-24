import os
import gradio as gr
from cardiopulse import CardioPulse

_HERE = os.path.dirname(__file__)
_NPZ = os.path.join(_HERE, "cardiopulse_heart.npz")
_PKL = os.path.join(_HERE, "cardiopulse_heart.pkl")
if os.path.exists(_NPZ):
    model = CardioPulse.load(_NPZ, allow_pickle=False)
else:
    model = CardioPulse.load(_PKL, allow_pickle=True)

SEX_MAP = {"Female": 0, "Male": 1}
CP_MAP = {"Typical Angina": 1, "Atypical Angina": 2, "Non-Anginal Pain": 3, "Asymptomatic": 4}
YN_MAP = {"Unknown / Not Tested": None, "No": 0, "Yes": 1}
RESTECG_MAP = {"Unknown / Not Tested": None, "Normal": 0, "ST-T Wave Abnormality": 1, "LV Hypertrophy": 2}
SLOPE_MAP = {"Unknown / Not Tested": None, "Upsloping": 1, "Flat": 2, "Downsloping": 3}
CA_MAP = {"Unknown / Not Tested": None, "0": 0, "1": 1, "2": 2, "3": 3}
THAL_MAP = {"Unknown / Not Tested": None, "Normal": 3, "Fixed Defect": 6, "Reversible Defect": 7}


def _opt_num(val):
    return None if val is None else float(val)


def predict_cardio(
    age, sex, cp, trestbps, chol, fbs, restecg,
    thalach, exang, oldpeak, slope, ca, thal, mode
):
    patient = {
        "age": float(age) if age is not None else None,
        "sex": SEX_MAP.get(sex),
        "cp": CP_MAP.get(cp),
        "trestbps": _opt_num(trestbps),
        "chol": _opt_num(chol),
        "fbs": YN_MAP.get(fbs),
        "restecg": RESTECG_MAP.get(restecg),
        "thalach": _opt_num(thalach),
        "exang": YN_MAP.get(exang),
        "oldpeak": _opt_num(oldpeak),
        "slope": SLOPE_MAP.get(slope),
        "ca": CA_MAP.get(ca),
        "thal": THAL_MAP.get(thal),
    }
    thr = 0.40 if "Screening" in mode else 0.50
    res = model.explain_patient(patient, threshold=thr, top_k=13)

    label = "Elevated Risk Signal" if res["prediction"] == 1 else "Lower Risk Signal"
    wf, wb, wl = res["weights"]

    summary = (
        f"### {label} — **{res['risk_percent']:.1f}%** calibrated estimate\n"
        f"- **Baseline cohort risk:** `{res['baseline_percent']:.1f}%` | **Threshold:** `{thr:.2f}` | "
        f"**Missingness routing impact:** `{res['missing_impact_pct']:+.2f}%`\n"
        f"- **Sub-engine breakdown:** Forest `{res['forest_percent']:.1f}%` (w={wf:.2f}) · "
        f"Boost `{res['boost_percent']:.1f}%` (w={wb:.2f}) · Linear `{res['linear_percent']:.1f}%` (w={wl:.2f})\n\n"
        f"> **Educational research demo only — NOT medical advice.** Trained on 920 public UCI patient records "
        f"(four hospital cohorts with known missingness differences). Never use this tool for clinical diagnosis."
    )

    rows = []
    for f in res["top_factors"]:
        val_str = "Missing (native NaN)" if f["is_missing"] else f"{f['value']:.2f}"
        rows.append([f["feature"], val_str, f"{f['impact_pct']:+.2f}%"])

    return summary, rows


with gr.Blocks(title="CardioPulse v1.1.0 — Open-Source Pure-NumPy Tabular ML") as demo:
    gr.Markdown(
        "# CardioPulse v1.1.0\n"
        "Zero-dependency pure-NumPy ensemble (**Forest + Gradient Boosting + Linear + Platt Calibration**) "
        "with **native missing-value routing**, **safe `.npz` model loading**, and **exact additive explanations**.\n\n"
        "Leave optional labs blank or pick **Unknown / Not Tested** — CardioPulse handles `NaN` natively and reports its routing impact."
    )

    with gr.Row():
        with gr.Column():
            age = gr.Number(label="Age (years)", value=54, minimum=18, maximum=100)
            sex = gr.Dropdown(label="Sex", choices=list(SEX_MAP.keys()), value="Male")
            cp = gr.Dropdown(label="Chest Pain Type", choices=list(CP_MAP.keys()), value="Asymptomatic")
            trestbps = gr.Number(label="Resting BP (mmHg, blank = unknown)", value=135)
            chol = gr.Number(label="Cholesterol (mg/dL, blank = unknown)", value=240)
            fbs = gr.Dropdown(label="Fasting Blood Sugar > 120 mg/dL", choices=list(YN_MAP.keys()), value="No")
            restecg = gr.Dropdown(label="Resting ECG", choices=list(RESTECG_MAP.keys()), value="Normal")

        with gr.Column():
            thalach = gr.Number(label="Max Heart Rate (bpm, blank = unknown)", value=145)
            exang = gr.Dropdown(label="Exercise-Induced Angina", choices=list(YN_MAP.keys()), value="No")
            oldpeak = gr.Number(label="ST Depression / Oldpeak (blank = unknown)", value=1.2)
            slope = gr.Dropdown(label="Peak ST Slope", choices=list(SLOPE_MAP.keys()), value="Flat")
            ca = gr.Dropdown(label="Major Vessels (Fluoroscopy)", choices=list(CA_MAP.keys()), value="Unknown / Not Tested")
            thal = gr.Dropdown(label="Thalassemia Test", choices=list(THAL_MAP.keys()), value="Unknown / Not Tested")
            mode = gr.Dropdown(
                label="Decision Threshold Mode",
                choices=["Balanced (0.50)", "High-Recall Screening (0.40)"],
                value="Balanced (0.50)",
            )

    btn = gr.Button("Analyze & Explain", variant="primary")
    out_md = gr.Markdown()
    out_tbl = gr.Dataframe(headers=["Feature", "Input Value", "Exact Risk Impact (%)"], label="Additive Explanation Breakdown")

    btn.click(
        fn=predict_cardio,
        inputs=[age, sex, cp, trestbps, chol, fbs, restecg, thalach, exang, oldpeak, slope, ca, thal, mode],
        outputs=[out_md, out_tbl],
    )

if __name__ == "__main__":
    demo.launch()
