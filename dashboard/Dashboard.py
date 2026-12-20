import os
import subprocess
import sys
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AI-Powered Project Risk Prediction Dashboard", layout="wide")
st.title("AI-Powered Project Risk Prediction Dashboard")

# Maps display names to: (script_filename, saved_plot_filename, saved_pipeline_filename)
models = [
    ("Model 1: Logistic Regression", "../src/01_data_exploration.py", "LogisticRegression_ROC.png", "../models/model_1_pipeline.pkl"),
    ("Model 2: Decision Tree", "../src/Decision_Tree_Risk_Prediction.py", "DecisionTree_ROC.png", "../models/model_2_pipeline.pkl"),
    ("Model 3: Random Forest", "../src/Random_Forest_RP.py", "RandomForest_ROC.png", "../models/model_3_pipeline.pkl"),
    ("Model 4: Gradient Boosting", "../src/Gradient_Boosting_RP.py", "GradientBoosting_ROC.png", "../models/model_4_pipeline.pkl"),
    ("Model 5: Extra Trees Forest", "../src/ExtraTrees_Forest_RP.py", "ExtraTreesForest_ROC.png", "../models/model_5_pipeline.pkl"),
    ("Model 6: Hist Gradient Boosting", "../src/Hist_Gradient_Boosting_RP.py", "HistGradientBoosting_ROC.png", "../models/model_6_pipeline.pkl"),
    ("Model 7: Cat Boost", "../src/CatBoost_RP.py", "CatBoost_ROC.png", "../models/model_7_pipeline.pkl"),
]

# Initialize session state so results stay visible on screen
if "model_results" not in st.session_state:
    st.session_state.model_results = {}

# ==============================================================================
# PART 1: TRAIN & EVALUATE ALL 7 MODELS (SCORES, CONFUSION MATRIX, ROC CURVES)
# ==============================================================================
st.subheader("1. Train & Evaluate All 7 Models")

if st.button("Run All 7 Models & Evaluate", type="primary"):
    st.session_state.model_results = {}
    progress = st.progress(0)

    for idx, (label, script_path, plot_path, pkl_path) in enumerate(models):
        with st.spinner(f"Running {label} ({script_path})..."):
            if os.path.exists(plot_path):
                os.remove(plot_path)

            proc = subprocess.run(
                [sys.executable, script_path],
                capture_output=True,
                text=True,
            )

            st.session_state.model_results[label] = {
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "returncode": proc.returncode,
                "plot_path": plot_path if os.path.exists(plot_path) else None,
                "pkl_path": pkl_path if os.path.exists(pkl_path) else None,
            }
        progress.progress((idx + 1) / len(models))

    st.success("All 7 models finished running!")

if st.session_state.model_results:
    tabs = st.tabs([m[0] for m in models])

    for tab, (label, _, _, _) in zip(tabs, models):
        with tab:
            res = st.session_state.model_results[label]
            col_scores, col_plot = st.columns([1.2, 1])

            with col_scores:
                st.subheader("Printed Evaluation Scores & Confusion Matrix")
                if res["returncode"] == 0:
                    st.code(res["stdout"], language="text")
                else:
                    st.error(f"Error running {label}:")
                    st.code(res["stderr"], language="text")

            with col_plot:
                st.subheader("ROC Curve")
                if res["plot_path"]:
                    st.image(res["plot_path"], use_container_width=True)
                else:
                    st.warning("No plot image generated. Check plt.savefig() in script.")

# ==============================================================================
# PART 2: PREDICT RISK FOR NEW INPUTS ACROSS ALL 7 TRAINED MODELS
# ==============================================================================
st.divider()
st.subheader("2. Predict Project Risk From User Inputs")

col1, col2, col3 = st.columns(3)
with col1:
    team_size = st.number_input("Team Size", min_value=1, value=5)
    planned_duration = st.number_input("Planned Duration (Days)", min_value=1, value=100)
with col2:
    requirements_changes = st.number_input("Requirement Changes", min_value=0, value=2)
    project_status = st.selectbox("Project Status", ["inprogress", "hold", "completed"])
with col3:
    open_blockers = st.number_input("Open Blockers", min_value=0, value=1)

if st.button("Predict Risk"):
    # Create 1-row DataFrame with the exact column names passed to pipeline.fit(X_train, y_train)
    input_df = pd.DataFrame([{
        "team_size_count": team_size,
        "requirement_changes_count": requirements_changes,
        "open_blockers_count": open_blockers,
        "planned_duration_days": planned_duration,
        "project_status": project_status,
    }])

    prediction_results = []
    for label, _, _, pkl_path in models:
        if os.path.exists(pkl_path):
            loaded_pipeline = joblib.load(pkl_path)
            pred = int(loaded_pipeline.predict(input_df)[0])
            prob = round(float(loaded_pipeline.predict_proba(input_df)[0][1]) * 100, 1)

            prediction_results.append({
                "Model": label,
                "Predicted Flag": pred,
                "Risk Outcome": "High Risk (1)" if pred == 1 else "Low Risk (0)",
                "High-Risk Probability (%)": f"{prob}%",
            })
        else:
            prediction_results.append({
                "Model": label,
                "Predicted Flag": "N/A",
                "Risk Outcome": f"Missing {pkl_path} — click 'Run All 7 Models' first",
                "High-Risk Probability (%)": "N/A",
            })

    st.dataframe(pd.DataFrame(prediction_results), use_container_width=True)
