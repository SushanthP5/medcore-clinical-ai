import sqlite3
from datetime import datetime
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

st.set_page_config(
    page_title="MedCore AI | Clinical Differential Engine",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded"
)

def get_db_connection():
    return sqlite3.connect("medical_db.sqlite")

@st.cache_resource
def load_ai_engine():
    model = joblib.load("massive_lgbm_model.joblib")
    le = joblib.load("massive_label_encoder.joblib")
    features = joblib.load("massive_features.joblib")
    return model, le, features

@st.cache_data
def load_anatomy_and_symptoms():
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT part_id, name FROM body_parts ORDER BY name")
    parts = dict(cur.fetchall())
    cur.execute("SELECT code_name, description, part_id FROM symptoms ORDER BY description")
    sym_rows = cur.fetchall()
    cur.close()
    conn.close()
    return parts, sym_rows

def fetch_cause_details(disease_name):
    conn = get_db_connection()
    cur = conn.cursor()
    cur.execute("SELECT cause_id, type, description FROM causes WHERE name = ?", (disease_name,))
    cause = cur.fetchone()
    associated = []
    if cause:
        cur.execute(
            """
            SELECT s.description, cs.prevalence
            FROM cause_symptom cs
            JOIN symptoms s ON cs.symptom_id = s.symptom_id
            WHERE cs.cause_id = ?
            ORDER BY cs.prevalence DESC LIMIT 8
            """,
            (cause[0],)
        )
        associated = cur.fetchall()
    cur.close()
    conn.close()
    return cause, associated

model, le, features = load_ai_engine()
parts_dict, sym_rows = load_anatomy_and_symptoms()

st.title("🩺 MedCore AI — Clinical Differential Diagnosis Engine")
st.caption("Trained on 209,115 Patient Profiles • 634 Medical & Physical Conditions • 377 Anatomical Symptoms • LightGBM + SQLite")

k1, k2, k3, k4 = st.columns(4)
k1.metric("Clinical Corpus", "209,115 Records")
k2.metric("Conditions Indexed", f"{len(le.classes_)} Classes")
k3.metric("Symptom Features", f"{len(features)} Biomarkers")
k4.metric("Top-3 Validation Acc.", "95.21%", "+10.86% vs Baseline")

st.divider()

st.sidebar.header("Patient Intake & Triage")
patient_age = st.sidebar.number_input("Patient Age", min_value=1, max_value=110, value=32)
patient_sex = st.sidebar.selectbox("Biological Sex", ["Male", "Female", "Other"])

st.sidebar.divider()
st.sidebar.subheader("1. Anatomical Regions")
selected_part_names = st.sidebar.multiselect(
    "Filter by affected body systems:",
    options=list(parts_dict.values()),
    default=["General / Systemic", "Nervous System", "Stomach"]
)

selected_part_ids = {pid for pid, name in parts_dict.items() if name in selected_part_names}
filtered_symptoms = [(code, desc) for code, desc, pid in sym_rows if pid in selected_part_ids]

st.sidebar.subheader("2. Presenting Symptoms")
desc_to_code = {f"{desc}": code for code, desc in filtered_symptoms}
chosen_labels = st.sidebar.multiselect(
    "Search & select all active symptoms:",
    options=list(desc_to_code.keys())
)
active_codes = {desc_to_code[lbl] for lbl in chosen_labels}

tab_diag, tab_kb, tab_arch = st.tabs([
    "Differential Diagnosis & XAI",
    "SQLite Clinical Knowledge Explorer",
    "System Architecture & Validation"
])

with tab_diag:
    if not active_codes:
        st.info("Select anatomical regions and presenting symptoms in the left sidebar to run real-time differential diagnosis.")
    else:
        if ("chest_pain" in active_codes and ("shortness_of_breath" in active_codes or "breathlessness" in active_codes)) or (
            "weakness_of_one_body_side" in active_codes and "slurred_speech" in active_codes
        ):
            st.error("URGENT CLINICAL RED FLAG DETECTED: High-risk symptom combination requires immediate emergency hospital evaluation.")

        input_df = pd.DataFrame([[1 if f in active_codes else 0 for f in features]], columns=features, dtype=np.uint8)
        probs = model.predict_proba(input_df.values)[0]
        top5_idx = np.argsort(probs)[::-1][:5]

        col_left, col_right = st.columns([1.15, 1])

        with col_left:
            st.subheader("Top-5 Differential Diagnosis Ranking")
            for rank, idx in enumerate(top5_idx, start=1):
                cond_name = le.classes_[idx].title()
                raw_name = le.classes_[idx]
                conf = probs[idx] * 100
                c_info, _ = fetch_cause_details(raw_name)
                c_type = c_info[1] if c_info else "Disease"
                with st.container(border=True):
                    st.markdown(f"**#{rank} {cond_name}** &nbsp;|&nbsp; `{c_type}`")
                    st.write(f"Calibrated Confidence: **{conf:.2f}%**")
                    st.progress(float(min(probs[idx], 1.0)))

            top_raw = le.classes_[top5_idx[0]]
            cause_info, assoc_syms = fetch_cause_details(top_raw)
            if cause_info:
                _, c_type, c_desc = cause_info
                st.subheader(f"Primary Clinical Profile: {top_raw.title()}")
                st.write(c_desc)
                if assoc_syms:
                    st.markdown("**Hallmark Symptoms in Empirical Cohort:**")
                    cols_s = st.columns(2)
                    for i, (s_desc, prev) in enumerate(assoc_syms):
                        cols_s[i % 2].markdown(f"• **{s_desc}** (`{prev * 100:.0f}%`)")

            report_text = (
                f"MEDCORE AI - CLINICAL TRIAGE SUMMARY\n"
                f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
                f"Patient Profile: {patient_age} yrs | {patient_sex}\n"
                f"Presenting Symptoms: {', '.join(chosen_labels)}\n\n"
                f"TOP-5 DIFFERENTIAL PREDICTIONS:\n"
                + "\n".join([f"{r}. {le.classes_[i].title()} ({probs[i] * 100:.2f}%)" for r, i in enumerate(top5_idx, 1)])
                + "\n\nDISCLAIMER: Decision-support prototype only. Consult a licensed physician."
            )
            st.download_button(
                "Download Clinical Triage Report (.txt)",
                data=report_text,
                file_name="clinical_triage_report.txt",
                mime="text/plain"
            )

        with col_right:
            st.subheader(f"Explainable AI (SHAP): Why {le.classes_[top5_idx[0]].title()}?")
            top_cls = top5_idx[0]
            contribs = model.predict(input_df.values, pred_contrib=True)[0]
            n_feat = len(features)
            start_idx = top_cls * (n_feat + 1)
            cls_shap = contribs[start_idx : start_idx + n_feat]

            shap_df = pd.DataFrame({
                "Symptom": [f.replace("_", " ").title() for f in features],
                "Impact": cls_shap
            }).sort_values(by="Impact", key=abs, ascending=True).tail(10)

            fig = px.bar(
                shap_df,
                x="Impact",
                y="Symptom",
                orientation="h",
                color=shap_df["Impact"] > 0,
                color_discrete_map={True: "#dc2626", False: "#0284c7"},
                labels={"Impact": "SHAP Log-Odds Contribution", "Symptom": ""}
            )
            fig.update_layout(showlegend=False, height=420, margin=dict(l=10, r=10, t=10, b=10))
            st.plotly_chart(fig, use_container_width=True)
            st.caption("Red bars indicate symptoms pushing the model toward this diagnosis; blue bars indicate opposing signals.")

with tab_kb:
    st.subheader("Searchable SQLite Clinical Knowledge Graph")
    search_q = st.text_input(
        "Search any of the 634 conditions in your SQL database:",
        placeholder="e.g., migraine, dengue, hypertension, fracture..."
    )
    conn = get_db_connection()
    if search_q:
        df_kb = pd.read_sql_query(
            "SELECT name AS Condition, type AS Category, description AS Clinical_Overview FROM causes WHERE name LIKE ? LIMIT 25",
            conn,
            params=(f"%{search_q.lower()}%",)
        )
    else:
        df_kb = pd.read_sql_query(
            "SELECT name AS Condition, type AS Category, description AS Clinical_Overview FROM causes LIMIT 25",
            conn
        )
    conn.close()
    st.dataframe(df_kb, use_container_width=True, hide_index=True)

with tab_arch:
    st.subheader("End-to-End Machine Learning & Relational Architecture")
    st.markdown(
        """
        * **Data Pipeline (`etl_massive_scale.py`):** Ingested 209,115 clinical records across 634 medical/physical conditions and 377 symptoms, computing empirical symptom prevalence weights into a normalized 4-table SQLite schema (`body_parts`, `symptoms`, `causes`, `cause_symptom`).
        * **Inference Engine (`train_massive_ai.py`):** Histogram-based multiclass LightGBM gradient boosted decision trees trained on binary symptom vectors with stratified validation (**85.26% Top-1 / 95.21% Top-3 accuracy**).
        * **Explainability & Safety:** Real-time native LightGBM TreeSHAP feature attribution paired with deterministic red-flag triage rules.
        """
    )
