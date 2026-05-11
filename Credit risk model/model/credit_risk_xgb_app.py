"""
Credit Risk PD Model — XGBoost · Streamlit UI v5
Fixes:
  - applymap → map (pandas ≥ 2.1 / Streamlit deprecation)
  - Sidebar fully removed (static layout)
  - Hyperparameter tuning & column selection in Train tab only
Run: streamlit run credit_risk_xgb_app.py
"""

import os, io, re, time, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
from datetime import datetime

from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, roc_auc_score, confusion_matrix,
    roc_curve, precision_recall_curve, average_precision_score
)
from xgboost import XGBClassifier
import shap

warnings.filterwarnings("ignore", category=UserWarning)

st.set_page_config(
    page_title="CreditRisk AI · XGBoost",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Fully static layout: hide sidebar, menu, footer ──────────────────────────
st.markdown("""
<style>
[data-testid="collapsedControl"]        { display: none !important; }
[data-testid="stSidebar"]               { display: none !important; }
section[data-testid="stSidebarContent"] { display: none !important; }
#MainMenu  { visibility: hidden; }
footer     { visibility: hidden; }
header     { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;500;600&display=swap');
    html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
    .stApp { background-color: #f0f2f8; }
    div[data-testid="metric-container"] {
        background: #fff; border: 1px solid #d0d7de; border-radius: 8px;
        padding: 1rem 1.25rem; box-shadow: 0 1px 3px rgba(0,0,0,0.06);
    }
    div[data-testid="metric-container"] label {
        color: #656d76 !important; font-size: 11px !important;
        text-transform: uppercase; letter-spacing: 0.6px; font-weight: 600;
    }
    div[data-testid="metric-container"] [data-testid="stMetricValue"] {
        font-size: 26px !important; font-weight: 600 !important;
        color: #0d1117 !important; font-family: 'IBM Plex Mono', monospace !important;
    }
    .section-header {
        font-size: 10px; font-weight: 700; text-transform: uppercase;
        letter-spacing: 1.2px; color: #656d76; margin: 1.5rem 0 0.75rem;
        padding-bottom: 6px; border-bottom: 2px solid #e1e4e8;
    }
    .ctrl-card {
        background: #fff; border: 1px solid #d0d7de;
        border-radius: 10px; padding: 1.2rem 1.4rem; margin-bottom: 0.8rem;
    }
    .reject-card {
        background: #fff5f5; border: 1px solid #f5c6cb;
        border-left: 4px solid #e74c3c; border-radius: 6px;
        padding: 1rem 1.25rem; margin-bottom: 0.6rem;
    }
    .approve-card {
        background: #f0fff4; border: 1px solid #c3e6cb;
        border-left: 4px solid #27ae60; border-radius: 6px;
        padding: 1rem 1.25rem; margin-bottom: 0.6rem;
    }
    .warn-card {
        background: #fffbf0; border: 1px solid #ffeaa7;
        border-left: 4px solid #f39c12; border-radius: 6px;
        padding: 1rem 1.25rem; margin-bottom: 0.6rem;
    }
    .verdict-rejected {
        background: #fff0f0; border: 2px solid #e74c3c;
        border-radius: 10px; padding: 1.5rem; text-align: center;
    }
    .verdict-approved {
        background: #f0fff4; border: 2px solid #27ae60;
        border-radius: 10px; padding: 1.5rem; text-align: center;
    }
    .log-box {
        background: #0d1117; border: 1px solid #21262d; border-radius: 6px;
        padding: 1rem; font-family: 'IBM Plex Mono', monospace; font-size: 11px;
        color: #8b949e; max-height: 240px; overflow-y: auto; line-height: 1.9;
    }
    .metric-badge {
        display: inline-block; background: #ddf4ff; color: #0969da;
        font-size: 11px; font-weight: 600; padding: 2px 8px;
        border-radius: 20px; font-family: 'IBM Plex Mono', monospace; margin: 2px;
    }
    .metric-badge-green { background: #dafbe1; color: #1a7f37; }
    .metric-badge-red   { background: #ffebe9; color: #cf222e; }
    .top-bar {
        background: #0d1117; border-radius: 10px;
        padding: 1rem 1.5rem; margin-bottom: 1.2rem;
        display: flex; align-items: center; justify-content: space-between;
    }
    .stButton > button {
        background: #0969da; color: white; border: none;
        border-radius: 6px; padding: 0.5rem 1.5rem;
        font-weight: 600; font-size: 13px;
    }
    .stButton > button:hover { background: #0860c7; }
    .stTabs [data-baseweb="tab-list"] {
        background: #fff; border-radius: 8px;
        border: 1px solid #d0d7de; padding: 4px; gap: 2px;
    }
    .stTabs [aria-selected="true"] {
        background: #0d1117 !important; color: white !important; border-radius: 5px;
    }
    .stProgress > div > div { background: #0969da; }
    .stExpander {
        border: 1px solid #d0d7de !important; border-radius: 10px !important;
        background: #fff !important; margin-bottom: 0.6rem !important;
    }
    div[data-testid="stExpanderDetails"] { background: #fff; border-radius: 0 0 10px 10px; }
</style>
""", unsafe_allow_html=True)

# ── Session state ─────────────────────────────────────────────────────────────
for key, default in {
    "model_trained": False, "pipeline": None, "model_results": None,
    "feature_insights": None, "shap_importance": None,
    "numeric_features": [], "categorical_features": [],
    "train_logs": [], "X_train": None, "X_test": None,
    "y_train": None, "y_test": None, "df_shape": None,
    "cols_df": None, "lift_df": None, "ks_stat": None, "gini": None,
    "best_threshold": 0.5, "shap_vals": None, "X_t_shap": None,
    "all_columns": [], "selected_features": [], "batch_results": None,
    "cfg_binned_cols": "",
    "cfg_force_numeric": "",
    "cfg_force_cat": "",
    "cfg_leakage_kw": "",
    "cfg_drop_empty": True,
    "cfg_remove_leakage": True,
    "cfg_drop_id": True,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default


def ts():
    return datetime.now().strftime("%H:%M:%S")


def log(msg, level="info"):
    c = {"info": "#58a6ff", "ok": "#3fb950", "warn": "#d29922", "err": "#f85149"}.get(level, "#8b949e")
    st.session_state.train_logs.append(f'<span style="color:{c}">[{ts()}] {msg}</span>')


def extract_number(val):
    val = str(val).replace(',', '').lower().strip()
    if val in ["nan", "", "none", "missing", "-", "–", "—"]:
        return np.nan
    val = val.replace('–', '-').replace('—', '-')
    nums = re.findall(r"[-+]?\d*\.?\d+", val)
    if not nums:
        return np.nan
    floats = [float(n) for n in nums]
    return float(np.mean(floats))


def apply_raw_preprocessing(X, binned_cols_input, force_numeric, force_cat,
                             cfg_drop_empty=True, cfg_drop_id=True,
                             cfg_remove_leakage=True, leakage_kw=""):
    X = X.copy()

    if cfg_drop_empty:
        fe = [c for c in X.columns if X[c].isna().all()]
        if fe:
            X = X.drop(columns=fe)

    if cfg_drop_id:
        ic = [c for c in X.columns if "ID" in c.upper() or "CUST" in c.upper()]
        if ic:
            X = X.drop(columns=ic, errors="ignore")

    for col in [c.strip() for c in binned_cols_input.split(",") if c.strip()]:
        if col in X.columns:
            X[col] = X[col].apply(extract_number)

    for col in X.select_dtypes(include=["bool"]).columns:
        X[col] = X[col].astype(str)

    for col in X.select_dtypes(include=["object"]).columns:
        X[col] = X[col].astype(str)

    num_f = X.select_dtypes(include=[np.number]).columns.tolist()
    cat_f = X.select_dtypes(exclude=[np.number]).columns.tolist()

    if cfg_remove_leakage and leakage_kw:
        kws = [k.strip().upper() for k in leakage_kw.split(",") if k.strip()]
        cat_f = [c for c in cat_f if not any(k in c.upper() for k in kws)]

    for col in [c.strip() for c in force_numeric.split(",") if c.strip()]:
        if col in X.columns:
            X[col] = pd.to_numeric(X[col].apply(extract_number), errors="coerce")
            if col not in num_f:
                num_f.append(col)
            if col in cat_f:
                cat_f.remove(col)

    for col in [c.strip() for c in force_cat.split(",") if c.strip()]:
        if col in X.columns:
            X[col] = X[col].astype(str)
            if col not in cat_f:
                cat_f.append(col)
            if col in num_f:
                num_f.remove(col)

    num_f = [c for c in num_f if c in X.columns]
    cat_f = [c for c in cat_f if c in X.columns and c not in num_f]

    return X, num_f, cat_f


def get_feature_importances(pipeline, numeric_features, categorical_features):
    try:
        pre = pipeline.named_steps["preprocessor"]
        clf = pipeline.named_steps["clf"]
        tf = []
        for name, transformer, columns in pre.transformers_:
            if name == "num":
                tf.extend(columns)
            elif name == "cat":
                tf.extend(transformer.named_steps["onehot"].get_feature_names_out(columns))
        df_imp = pd.DataFrame({"feature": tf, "importance": clf.feature_importances_})
        df_imp["impact"] = df_imp["importance"].apply(
            lambda x: "High" if x > 0.05 else ("Medium" if x > 0.02 else "Low"))
        return df_imp.sort_values("importance", ascending=False).reset_index(drop=True)
    except:
        return pd.DataFrame()


def compute_shap_importance(pipeline, X_test, feature_names):
    try:
        X_t = pipeline.named_steps["preprocessor"].transform(X_test)
        clf = pipeline.named_steps["clf"]
        exp = shap.TreeExplainer(clf)
        sv = exp.shap_values(X_t)
        if isinstance(sv, list):
            sv = sv[1]
        mean_abs = np.abs(sv).mean(axis=0)
        df_s = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs})
        return df_s.sort_values("mean_abs_shap", ascending=False).reset_index(drop=True), sv, X_t
    except:
        return pd.DataFrame(), None, None


def ks_statistic(y_true, y_prob):
    df = pd.DataFrame({"y": y_true, "p": y_prob}).sort_values("p", ascending=False)
    df["cum_bad"] = (df["y"] == 1).cumsum() / (df["y"] == 1).sum()
    df["cum_good"] = (df["y"] == 0).cumsum() / (df["y"] == 0).sum()
    return float(np.max(np.abs(df["cum_bad"] - df["cum_good"])))


def lift_table(y_true, y_prob, n_bins=10):
    df = pd.DataFrame({"y": np.array(y_true), "p": np.array(y_prob)})
    df["decile"] = pd.qcut(df["p"].rank(method="first"), n_bins, labels=False) + 1
    base = df["y"].mean()
    s = df.groupby("decile").agg(
        total=("y", "count"), defaults=("y", "sum"),
        default_rate=("y", "mean"), avg_pd=("p", "mean")
    ).sort_index(ascending=False).reset_index()
    s["lift"] = s["default_rate"] / base
    return s


def evaluate_thresholds(y_true, y_prob):
    rows = []
    for t in np.linspace(0.1, 0.8, 71):
        yp = (y_prob >= t).astype(int)
        r = classification_report(y_true, yp, output_dict=True, zero_division=0)
        rows.append({"threshold": round(t, 3), "accuracy": r["accuracy"],
                     "precision_1": r.get("1", {}).get("precision", 0),
                     "recall_1": r.get("1", {}).get("recall", 0),
                     "f1_score": r["weighted avg"]["f1-score"]})
    return pd.DataFrame(rows)


def build_pipeline(numeric_features, categorical_features, params, spw):
    num_t = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler(with_mean=False))
    ])
    cat_t = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=True))
    ])
    transformers = []
    if numeric_features:
        transformers.append(("num", num_t, numeric_features))
    if categorical_features:
        transformers.append(("cat", cat_t, categorical_features))
    pre = ColumnTransformer(transformers=transformers, sparse_threshold=0.3)
    clf = XGBClassifier(
        n_estimators=params["n_estimators"], learning_rate=params["learning_rate"],
        max_depth=params["max_depth"], subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"], min_child_weight=params["min_child_weight"],
        gamma=params["gamma"], reg_alpha=params["reg_alpha"], reg_lambda=params["reg_lambda"],
        eval_metric="logloss", random_state=42, n_jobs=-1, scale_pos_weight=spw
    )
    return Pipeline([("preprocessor", pre), ("clf", clf)])


# ══════════════════════════════════════════════════════════════════════════════
# TOP BAR
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="top-bar">
  <div style="display:flex;align-items:center;gap:12px">
    <span style="font-size:24px">💳</span>
    <div>
      <div style="color:#e6edf3;font-size:17px;font-weight:600;font-family:'IBM Plex Mono',monospace">CreditRisk AI</div>
      <div style="color:#8b949e;font-size:11px">XGBoost · PD Model · SHAP · v5</div>
    </div>
  </div>
  <div style="color:#8b949e;font-size:12px">Probability of Default · Classification</div>
</div>
""", unsafe_allow_html=True)

if st.session_state.model_trained:
    r = st.session_state.model_results
    sb1, sb2, sb3, sb4 = st.columns(4)
    sb1.metric("AUC-ROC", f"{r['auc']:.4f}")
    sb2.metric("GINI", f"{st.session_state.gini:.4f}" if st.session_state.gini else "—")
    sb3.metric("KS Stat", f"{st.session_state.ks_stat:.4f}" if st.session_state.ks_stat else "—")
    sb4.metric("Accuracy", f"{r['accuracy']:.1%}")
    st.markdown("")

# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🗂️ Train Model", "📊 Results & Analysis",
    "📈 SHAP & Lift", "🔍 Predict Customer",
    "📦 Batch Test", "📁 Data Explorer"
])

# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — TRAIN
# ══════════════════════════════════════════════════════════════════════════════
with tab1:

    # ── Upload ───────────────────────────────────────────────────────────────
    st.markdown('<div class="section-header">Upload Training Data</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Drop your Excel or CSV file", type=["xlsx", "xls", "csv"])
    if uploaded_file:
        st.success(f"📄 **{uploaded_file.name}** — {uploaded_file.size / 1024:.0f} KB")
        try:
            uploaded_file.seek(0)
            df_prev = (pd.read_csv(uploaded_file, nrows=5)
                       if uploaded_file.name.endswith(".csv")
                       else pd.read_excel(uploaded_file, nrows=5))
            uploaded_file.seek(0)
            non_target = [c for c in df_prev.columns if c != "Default"]
            if set(non_target) != set(st.session_state.all_columns):
                st.session_state.all_columns = non_target
                st.session_state.selected_features = non_target
            st.dataframe(df_prev, use_container_width=True)
            st.caption(f"5 rows preview · {len(df_prev.columns)} columns detected")
        except Exception as e:
            st.error(f"Preview error: {e}")

    st.markdown("")

    # ── ROW A: XGBoost Hyperparameters ───────────────────────────────────────
    st.markdown('<div class="section-header">🔧 XGBoost Hyperparameters</div>', unsafe_allow_html=True)
    st.markdown('<div class="ctrl-card">', unsafe_allow_html=True)

    auto_tune = st.toggle("🔄 Auto Hyperparameter Tuning (RandomizedSearchCV)", value=False)
    if auto_tune:
        ac1, ac2, ac3 = st.columns([1, 1, 2])
        tune_cv = ac1.slider("CV Folds", 2, 10, 3)
        tune_iter = ac2.slider("Search Iterations", 5, 50, 10)
        ac3.info("Searches: n_estimators · max_depth · learning_rate · subsample · colsample_bytree · min_child_weight · gamma")
        cfg_params = {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 6,
                      "subsample": 0.8, "colsample_bytree": 0.8,
                      "min_child_weight": 1, "gamma": 0, "reg_alpha": 0, "reg_lambda": 1}
    else:
        hc1, hc2, hc3 = st.columns(3)
        with hc1:
            st.markdown("**Tree structure**")
            n_est = st.number_input("n_estimators", 50, 2000, 300, 50)
            md = st.slider("max_depth", 2, 12, 6)
            mcw = st.slider("min_child_weight", 1, 20, 1)
        with hc2:
            st.markdown("**Learning & sampling**")
            lr = st.select_slider("learning_rate",
                                  options=[0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3], value=0.05)
            sub = st.slider("subsample", 0.5, 1.0, 0.8, 0.05)
            gam = st.select_slider("gamma", options=[0, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0], value=0)
        with hc3:
            st.markdown("**Regularisation**")
            cst = st.slider("colsample_bytree", 0.5, 1.0, 0.8, 0.05)
            ra = st.select_slider("reg_alpha", options=[0, 0.01, 0.1, 0.5, 1.0, 5.0], value=0)
            rl = st.select_slider("reg_lambda", options=[0.1, 0.5, 1.0, 2.0, 5.0, 10.0], value=1.0)
        cfg_params = {"n_estimators": int(n_est), "learning_rate": lr, "max_depth": md,
                      "subsample": sub, "colsample_bytree": cst, "min_child_weight": mcw,
                      "gamma": gam, "reg_alpha": ra, "reg_lambda": rl}
        st.caption("Active: " + "  ·  ".join([f"**{k}** = {v}" for k, v in cfg_params.items()]))

    st.markdown('</div>', unsafe_allow_html=True)

    # ── ROW B: Split/Threshold | Data Cleaning | Force Types ─────────────────
    rb1, rb2, rb3 = st.columns(3)

    with rb1:
        st.markdown('<div class="section-header">📊 Train / Test Split & Threshold</div>', unsafe_allow_html=True)
        st.markdown('<div class="ctrl-card">', unsafe_allow_html=True)
        cfg_split = st.slider("Test Split %", 10, 40, 20, 5)
        st.caption(f"Train: {100 - cfg_split}%  ·  Test: {cfg_split}%")
        cfg_threshold = st.slider("Decision Threshold", 0.05, 0.95, 0.5, 0.05)
        st.caption(f"PD ≥ {cfg_threshold:.0%} → **REJECTED**")
        st.markdown('</div>', unsafe_allow_html=True)

    with rb2:
        st.markdown('<div class="section-header">🧹 Data Cleaning & Leakage</div>', unsafe_allow_html=True)
        st.markdown('<div class="ctrl-card">', unsafe_allow_html=True)
        cfg_drop_empty = st.checkbox("Drop fully-empty columns", value=True)
        cfg_remove_leakage = st.checkbox("Remove location leakage", value=True)
        cfg_drop_id = st.checkbox("Drop ID-like columns", value=True)
        leakage_kw = st.text_input("Leakage keywords (comma separated)",
                                   "ZONE,REGION,CLUSTER,BRANCH,UNIT,HUB")
        binned_cols_input = st.text_input("Binned cols → midpoint",
                                          "TOTAL_LOAN_AMOUNT,LOAN_TENURE,AGE,spouse_age")
        st.markdown('</div>', unsafe_allow_html=True)

    with rb3:
        st.markdown('<div class="section-header">🔀 Force Column Data Types</div>', unsafe_allow_html=True)
        st.markdown('<div class="ctrl-card">', unsafe_allow_html=True)
        force_numeric = st.text_input("Force NUMERIC (comma separated)",
                                      "LOAN_TENURE,CYCLE,AGE,EMI_AMOUNT")
        st.caption("Use when numeric-looking cols are stored as strings")
        force_cat = st.text_input("Force CATEGORICAL (comma separated)",
                                  "Product_category,PAYMENT_MODE")
        st.caption("Use when category codes are stored as integers")
        st.markdown('</div>', unsafe_allow_html=True)

    # ── ROW C: Feature / Column Selection ────────────────────────────────────
    st.markdown('<div class="section-header">📋 Feature / Column Selection</div>', unsafe_allow_html=True)
    st.markdown('<div class="ctrl-card">', unsafe_allow_html=True)
    if st.session_state.all_columns:
        all_cols = st.session_state.all_columns
        col_a, col_b = st.columns([4, 1])
        with col_a:
            selected = st.multiselect(
                "Select columns to include in training (leave empty = use all)",
                options=all_cols,
                default=st.session_state.selected_features if st.session_state.selected_features else all_cols,
                key="col_selector"
            )
            st.session_state.selected_features = selected
        with col_b:
            st.metric("Selected", f"{len(selected)}")
            st.metric("Total", f"{len(all_cols)}")
            sa_col, ca_col = st.columns(2)
            if sa_col.button("✅ All"):
                st.session_state.selected_features = all_cols
                st.rerun()
            if ca_col.button("❌ Clear"):
                st.session_state.selected_features = []
                st.rerun()
    else:
        st.info("⬆️ Upload a training file above — column names will appear here automatically.")
    st.markdown('</div>', unsafe_allow_html=True)

    # ── Training Pipeline Steps & Run Button ─────────────────────────────────
    st.markdown('<div class="section-header">Training Pipeline</div>', unsafe_allow_html=True)
    run_col, status_col = st.columns([1, 3])
    with run_col:
        run_btn = st.button("▶ Run XGBoost Training", use_container_width=True)
        if st.session_state.model_trained:
            if st.button("🔄 Reset & Retrain", use_container_width=True):
                for k in ["model_trained", "pipeline", "model_results", "feature_insights",
                          "shap_importance", "shap_vals", "X_t_shap", "lift_df",
                          "ks_stat", "gini", "best_threshold", "batch_results", "train_logs"]:
                    st.session_state[k] = False if k == "model_trained" else (
                        None if k != "train_logs" else [])
                st.rerun()

    steps_def = [
        ("Load & validate", "Read file · check Default column"),
        ("Column selection", "Apply feature selection"),
        ("Clean & preprocess", "Drop empties/IDs · binned → numeric"),
        ("Feature engineering", "Impute → scale → one-hot encode"),
        ("Train / test split", "Stratified split"),
        ("Fit XGBoost", "Manual params or auto-tune"),
        ("Evaluate metrics", "AUC · GINI · KS · Lift"),
        ("SHAP explainability", "TreeExplainer · global importance"),
    ]

    with st.container():
        step_grid = st.columns(4)
        step_placeholders = []
        for i, (name, desc) in enumerate(steps_def):
            with step_grid[i % 4]:
                ph = st.empty()
                ph.markdown(f"""<div style="background:#fff;border:1px solid #e1e4e8;border-radius:8px;
                    padding:.6rem .8rem;margin-bottom:6px;opacity:0.45">
                  <div style="display:flex;align-items:center;gap:7px;margin-bottom:3px">
                    <div style="width:20px;height:20px;border-radius:4px;background:#e1e4e8;
                        display:flex;align-items:center;justify-content:center;
                        font-size:10px;font-weight:700;flex-shrink:0">{i + 1}</div>
                    <div style="font-size:12px;font-weight:600;color:#0d1117">{name}</div>
                  </div>
                  <div style="font-size:10px;color:#656d76;padding-left:27px">{desc}</div>
                </div>""", unsafe_allow_html=True)
                step_placeholders.append((ph, name, desc))

    st.markdown('<div class="section-header">Live Training Log</div>', unsafe_allow_html=True)
    log_placeholder = st.empty()
    log_placeholder.markdown(
        '<div class="log-box"><span style="color:#58a6ff">'
        '# Ready — configure above and click Run XGBoost Training</span></div>',
        unsafe_allow_html=True)

    # ══ TRAINING LOGIC ════════════════════════════════════════════════════════
    if run_btn:
        if not uploaded_file:
            st.error("Please upload a training file first.")
        else:
            st.session_state.train_logs = []

            def update_log():
                log_placeholder.markdown(
                    '<div class="log-box">' + "<br>".join(st.session_state.train_logs) + "</div>",
                    unsafe_allow_html=True)

            def mark_step(idx, state="done", extra=""):
                name, desc = steps_def[idx]
                icon = "✓" if state == "done" else ("✕" if state == "err" else f"{idx + 1}")
                bg = ("#1a7f37" if state == "done" else "#cf222e" if state == "err"
                      else "#0969da" if state == "active" else "#e1e4e8")
                color = "#fff" if state in ("done", "active", "err") else "#656d76"
                op = "1" if state != "idle" else "0.45"
                border_c = ("3fb950" if state == "done" else "cf222e" if state == "err"
                            else "0969da" if state == "active" else "e1e4e8")
                step_placeholders[idx][0].markdown(f"""<div style="background:#fff;border:1px solid #{border_c};
                    border-radius:8px;padding:.6rem .8rem;margin-bottom:6px;opacity:{op}">
                  <div style="display:flex;align-items:center;gap:7px;margin-bottom:3px">
                    <div style="width:20px;height:20px;border-radius:4px;background:{bg};
                        display:flex;align-items:center;justify-content:center;
                        font-size:10px;font-weight:700;flex-shrink:0;color:{color}">{icon}</div>
                    <div style="font-size:12px;font-weight:600;color:#0d1117">{name}</div>
                    <div style="font-size:10px;color:#656d76;font-family:'IBM Plex Mono',monospace;
                        margin-left:auto">{extra}</div>
                  </div>
                  <div style="font-size:10px;color:#656d76;padding-left:27px">{desc}</div>
                </div>""", unsafe_allow_html=True)

            pb = st.progress(0)
            try:
                # 0 Load
                mark_step(0, "active"); t0 = time.time()
                log("Loading data...", "info"); update_log()
                uploaded_file.seek(0)
                df = (pd.read_csv(uploaded_file)
                      if uploaded_file.name.endswith(".csv")
                      else pd.read_excel(uploaded_file))
                if "Default" not in df.columns:
                    st.error("❌ No 'Default' column!"); st.stop()
                y = df["Default"].astype(int)
                X = df.drop(columns=["Default"])
                log(f"Loaded {len(df):,} rows · {len(X.columns)} cols · Default rate: {y.mean():.1%}", "ok")
                update_log()
                mark_step(0, "done", f"{(time.time() - t0) * 1000:.0f}ms"); pb.progress(12)

                # 1 Column selection
                mark_step(1, "active"); t0 = time.time()
                sel = st.session_state.selected_features
                if sel:
                    avail = [c for c in sel if c in X.columns]
                    X = X[avail]
                    log(f"Using {len(avail)} selected columns", "ok")
                else:
                    log("All columns used (none deselected)", "warn")
                update_log()
                mark_step(1, "done", f"{(time.time() - t0) * 1000:.0f}ms"); pb.progress(25)

                # 2 Clean
                mark_step(2, "active"); t0 = time.time()
                log("Cleaning...", "info"); update_log()

                cols_df = pd.DataFrame({
                    "column": X.columns,
                    "dtype": [str(X[c].dtype) for c in X.columns],
                    "missing_count": [X[c].isna().sum() for c in X.columns],
                    "missing_pct": [X[c].isna().mean() * 100 for c in X.columns],
                }).sort_values("missing_pct", ascending=False)

                X, num_f, cat_f = apply_raw_preprocessing(
                    X,
                    binned_cols_input=binned_cols_input,
                    force_numeric=force_numeric,
                    force_cat=force_cat,
                    cfg_drop_empty=cfg_drop_empty,
                    cfg_drop_id=cfg_drop_id,
                    cfg_remove_leakage=cfg_remove_leakage,
                    leakage_kw=leakage_kw,
                )
                log(f"Numeric: {len(num_f)} · Categorical: {len(cat_f)}", "ok"); update_log()
                mark_step(2, "done", f"{(time.time() - t0) * 1000:.0f}ms"); pb.progress(37)
                if not num_f and not cat_f:
                    st.error("No usable features!"); st.stop()

                # 3 Pipeline
                mark_step(3, "active"); t0 = time.time()
                spw = float(y.value_counts()[0] / y.value_counts()[1])
                log(f"Building pipeline · scale_pos_weight={spw:.2f}", "info"); update_log()
                pipe = build_pipeline(num_f, cat_f, cfg_params, spw)
                mark_step(3, "done", f"{(time.time() - t0) * 1000:.0f}ms"); pb.progress(50)

                # 4 Split
                mark_step(4, "active"); t0 = time.time()
                X_train, X_test, y_train, y_test = train_test_split(
                    X, y, test_size=cfg_split / 100, stratify=y, random_state=42)
                log(f"Train: {len(X_train):,} · Test: {len(X_test):,}", "ok"); update_log()
                mark_step(4, "done", f"{(time.time() - t0) * 1000:.0f}ms"); pb.progress(60)

                # 5 Fit
                mark_step(5, "active"); t0 = time.time()
                if auto_tune:
                    log(f"Auto-tuning: {tune_iter} iterations, {tune_cv}-fold CV...", "info"); update_log()
                    param_grid = {
                        "clf__n_estimators": [100, 200, 300, 500],
                        "clf__max_depth": [3, 4, 5, 6, 7, 8],
                        "clf__learning_rate": [0.01, 0.05, 0.1, 0.2],
                        "clf__subsample": [0.6, 0.7, 0.8, 1.0],
                        "clf__colsample_bytree": [0.6, 0.7, 0.8, 1.0],
                        "clf__min_child_weight": [1, 3, 5],
                        "clf__gamma": [0, 0.1, 0.5],
                    }
                    rs = RandomizedSearchCV(pipe, param_distributions=param_grid,
                                           n_iter=tune_iter, cv=tune_cv, scoring="roc_auc",
                                           random_state=42, n_jobs=-1, verbose=0)
                    rs.fit(X_train, y_train)
                    pipe = rs.best_estimator_
                    bp = {k.replace("clf__", ""): v for k, v in rs.best_params_.items()}
                    log(f"Best CV AUC: {rs.best_score_:.4f}", "ok")
                    log(f"Best params: {bp}", "ok")
                else:
                    log(f"Fitting XGBoost: {cfg_params['n_estimators']} trees, "
                        f"depth={cfg_params['max_depth']}, lr={cfg_params['learning_rate']}", "info")
                    update_log()
                    pipe.fit(X_train, y_train)
                t1 = time.time() - t0
                log(f"Training done in {t1:.1f}s", "ok"); update_log()
                mark_step(5, "done", f"{t1:.1f}s"); pb.progress(72)

                # 6 Evaluate
                mark_step(6, "active"); t0 = time.time()
                y_prob = pipe.predict_proba(X_test)[:, 1]
                y_pred = (y_prob >= cfg_threshold).astype(int)
                auc = roc_auc_score(y_test, y_prob)
                gini = 2 * auc - 1
                ks = ks_statistic(y_test.values, y_prob)
                ap = average_precision_score(y_test, y_prob)
                acc = (y_pred == y_test.values).mean()
                clf_rep = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
                cm = confusion_matrix(y_test, y_pred)
                ldf = lift_table(y_test.values, y_prob)
                tdf = evaluate_thresholds(y_test.values, y_prob)
                best_t = tdf.loc[tdf["f1_score"].idxmax(), "threshold"]
                fi = get_feature_importances(pipe, num_f, cat_f)
                log(f"AUC:{auc:.4f} · GINI:{gini:.4f} · KS:{ks:.4f}", "ok")
                log(f"Accuracy:{acc:.1%} · Best-Threshold:{best_t:.2f}", "ok"); update_log()
                mark_step(6, "done", f"{(time.time() - t0) * 1000:.0f}ms"); pb.progress(86)

                # 7 SHAP
                mark_step(7, "active"); t0 = time.time()
                log("Computing SHAP...", "info"); update_log()
                feat_names = fi["feature"].values if not fi.empty else []
                shap_df, shap_vals, X_t = compute_shap_importance(pipe, X_test, feat_names)
                log(f"SHAP done · top driver: {shap_df.iloc[0]['feature'] if not shap_df.empty else 'N/A'}", "ok")
                log("✅ Complete — explore tabs above for results", "ok"); update_log()
                mark_step(7, "done", f"{(time.time() - t0):.1f}s"); pb.progress(100)

                # ── Store everything ──────────────────────────────────────────
                st.session_state.pipeline = pipe
                st.session_state.model_results = {
                    "auc": auc, "accuracy": acc, "ap": ap,
                    "clf_report": clf_rep, "cm": cm,
                    "y_test": y_test.values, "y_prob": y_prob, "y_pred": y_pred,
                    "thresh_df": tdf, "best_threshold": best_t
                }
                st.session_state.feature_insights = fi
                st.session_state.shap_importance = shap_df
                st.session_state.shap_vals = shap_vals
                st.session_state.X_t_shap = X_t
                st.session_state.numeric_features = num_f
                st.session_state.categorical_features = cat_f
                st.session_state.X_train = X_train
                st.session_state.X_test = X_test
                st.session_state.y_train = y_train
                st.session_state.y_test = y_test
                st.session_state.df_shape = df.shape
                st.session_state.model_trained = True
                st.session_state.cols_df = cols_df
                st.session_state.lift_df = ldf
                st.session_state.ks_stat = ks
                st.session_state.gini = gini
                st.session_state.best_threshold = best_t
                # Persist preprocessing config for batch/predict tabs
                st.session_state.cfg_binned_cols = binned_cols_input
                st.session_state.cfg_force_numeric = force_numeric
                st.session_state.cfg_force_cat = force_cat
                st.session_state.cfg_leakage_kw = leakage_kw
                st.session_state.cfg_drop_empty = cfg_drop_empty
                st.session_state.cfg_remove_leakage = cfg_remove_leakage
                st.session_state.cfg_drop_id = cfg_drop_id

                with status_col:
                    st.success(
                        f"✅ Training complete!   AUC={auc:.4f}   GINI={gini:.4f}   "
                        f"KS={ks:.4f}   Best-T={best_t:.2f}")
                st.balloons()

            except Exception as e:
                import traceback
                st.error(f"❌ {e}")
                log(f"ERROR: {e}", "err")
                update_log()
                st.code(traceback.format_exc())

# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — RESULTS
# ══════════════════════════════════════════════════════════════════════════════
with tab2:
    if not st.session_state.model_trained:
        st.info("🔬 Train a model first.")
    else:
        r = st.session_state.model_results
        fi = st.session_state.feature_insights
        st.markdown('<div class="section-header">Performance Metrics</div>', unsafe_allow_html=True)
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("AUC-ROC", f"{r['auc']:.4f}")
        m2.metric("GINI", f"{st.session_state.gini:.4f}")
        m3.metric("KS Stat", f"{st.session_state.ks_stat:.4f}")
        m4.metric("Accuracy", f"{r['accuracy']:.1%}")
        m5.metric("Avg Precision", f"{r['ap']:.4f}")
        cr = r["clf_report"]
        m6.metric("Recall (Default)", f"{cr.get('1', {}).get('recall', 0):.1%}")

        st.markdown('<div class="section-header">Evaluation Charts</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            fpr, tpr, _ = roc_curve(r["y_test"], r["y_prob"])
            fig, ax = plt.subplots(figsize=(4, 3.5))
            ax.plot(fpr, tpr, color="#0969da", lw=2, label=f'AUC={r["auc"]:.3f}')
            ax.fill_between(fpr, tpr, alpha=0.08, color="#0969da")
            ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.4)
            ax.set_xlabel("FPR", fontsize=10); ax.set_ylabel("TPR", fontsize=10)
            ax.set_title("ROC Curve", fontsize=11, fontweight="bold"); ax.legend(fontsize=9)
            ax.set_facecolor("#f8fafc"); fig.patch.set_facecolor("white"); ax.tick_params(labelsize=9)
            st.pyplot(fig, use_container_width=True); plt.close()
        with c2:
            pv, rv, _ = precision_recall_curve(r["y_test"], r["y_prob"])
            fig, ax = plt.subplots(figsize=(4, 3.5))
            ax.plot(rv, pv, color="#1a7f37", lw=2, label=f'AP={r["ap"]:.3f}')
            ax.fill_between(rv, pv, alpha=0.08, color="#1a7f37")
            ax.set_xlabel("Recall", fontsize=10); ax.set_ylabel("Precision", fontsize=10)
            ax.set_title("Precision-Recall", fontsize=11, fontweight="bold"); ax.legend(fontsize=9)
            ax.set_facecolor("#f8fafc"); fig.patch.set_facecolor("white"); ax.tick_params(labelsize=9)
            st.pyplot(fig, use_container_width=True); plt.close()
        with c3:
            yg = r["y_prob"][r["y_test"] == 0]
            yb = r["y_prob"][r["y_test"] == 1]
            fig, ax = plt.subplots(figsize=(4, 3.5))
            ax.hist(yg, bins=40, alpha=0.7, color="#1a7f37", label="Good (0)", density=True)
            ax.hist(yb, bins=40, alpha=0.7, color="#cf222e", label="Default (1)", density=True)
            ax.axvline(r.get("best_threshold", 0.5), color="#0969da", lw=2,
                       linestyle="--", label="Best Threshold")
            ax.set_xlabel("PD Score", fontsize=10); ax.set_ylabel("Density", fontsize=10)
            ax.set_title("Score Distribution", fontsize=11, fontweight="bold"); ax.legend(fontsize=9)
            ax.set_facecolor("#f8fafc"); fig.patch.set_facecolor("white"); ax.tick_params(labelsize=9)
            st.pyplot(fig, use_container_width=True); plt.close()

        c1, c2 = st.columns(2)
        with c1:
            st.markdown('<div class="section-header">Confusion Matrix</div>', unsafe_allow_html=True)
            cm = r["cm"]
            fig, ax = plt.subplots(figsize=(4, 3.5))
            labels = ["Good (0)", "Default (1)"]
            cc = [["#dafbe1", "#ffebe9"], ["#ffebe9", "#dafbe1"]]
            for i in range(2):
                for j in range(2):
                    ax.add_patch(plt.Rectangle((j, 1 - i), 1, 1, color=cc[i][j]))
                    ax.text(j + .5, 1.5 - i, f"{cm[i, j]:,}", ha="center", va="center",
                            fontsize=16, fontweight="bold", color="#0d1117")
                    ax.text(j + .5, 1.5 - i - .28,
                            {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}[(i, j)],
                            ha="center", va="center", fontsize=10, color="#656d76")
            ax.set_xlim(0, 2); ax.set_ylim(0, 2)
            ax.set_xticks([.5, 1.5]); ax.set_yticks([.5, 1.5])
            ax.set_xticklabels(labels, fontsize=10); ax.set_yticklabels(labels[::-1], fontsize=10)
            ax.set_xlabel("Predicted", fontsize=10); ax.set_ylabel("Actual", fontsize=10)
            ax.set_title("Confusion Matrix", fontsize=11, fontweight="bold")
            fig.patch.set_facecolor("white")
            st.pyplot(fig, use_container_width=True); plt.close()
        with c2:
            st.markdown('<div class="section-header">Classification Report</div>', unsafe_allow_html=True)
            cr_df = pd.DataFrame({
                "Class": ["Good (0)", "Default (1)", "Macro avg", "Weighted avg"],
                "Precision": [cr.get("0", {}).get("precision", 0),
                              cr.get("1", {}).get("precision", 0),
                              cr["macro avg"]["precision"],
                              cr["weighted avg"]["precision"]],
                "Recall": [cr.get("0", {}).get("recall", 0),
                           cr.get("1", {}).get("recall", 0),
                           cr["macro avg"]["recall"],
                           cr["weighted avg"]["recall"]],
                "F1-Score": [cr.get("0", {}).get("f1-score", 0),
                             cr.get("1", {}).get("f1-score", 0),
                             cr["macro avg"]["f1-score"],
                             cr["weighted avg"]["f1-score"]],
                "Support": [int(cr.get("0", {}).get("support", 0)),
                            int(cr.get("1", {}).get("support", 0)),
                            int(cr["macro avg"]["support"]),
                            int(cr["weighted avg"]["support"])]
            })
            st.dataframe(
                cr_df.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}",
                                    "F1-Score": "{:.3f}", "Support": "{:,}"}),
                use_container_width=True, hide_index=True)

        st.markdown('<div class="section-header">Threshold Optimisation</div>', unsafe_allow_html=True)
        tdf = r.get("thresh_df")
        if tdf is not None:
            ct1, ct2 = st.columns([2, 1])
            with ct1:
                fig, ax = plt.subplots(figsize=(8, 3))
                ax.plot(tdf["threshold"], tdf["f1_score"], color="#0969da", lw=2, label="F1 (weighted)")
                ax.plot(tdf["threshold"], tdf["precision_1"], color="#1a7f37", lw=1.5,
                        linestyle="--", label="Precision (Default)")
                ax.plot(tdf["threshold"], tdf["recall_1"], color="#cf222e", lw=1.5,
                        linestyle="--", label="Recall (Default)")
                ax.axvline(r["best_threshold"], color="#9a6700", lw=2, linestyle=":",
                           label=f"Best F1@{r['best_threshold']:.2f}")
                ax.set_xlabel("Threshold", fontsize=10); ax.set_ylabel("Score", fontsize=10)
                ax.set_title("Threshold vs Metrics", fontsize=11, fontweight="bold"); ax.legend(fontsize=9)
                ax.set_facecolor("#f8fafc"); fig.patch.set_facecolor("white")
                plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()
            with ct2:
                br = tdf.loc[tdf["f1_score"].idxmax()]
                st.metric("Best Threshold", f"{br['threshold']:.2f}")
                st.metric("F1 Score", f"{br['f1_score']:.4f}")
                st.metric("Precision", f"{br['precision_1']:.4f}")
                st.metric("Recall", f"{br['recall_1']:.4f}")

        if fi is not None and not fi.empty:
            st.markdown('<div class="section-header">XGBoost Feature Importance</div>', unsafe_allow_html=True)
            top_n = st.slider("Top N features", 5, min(50, len(fi)), 20)
            top_fi = fi.head(top_n)
            fig, ax = plt.subplots(figsize=(10, max(4, len(top_fi) * 0.38)))
            clrs = plt.cm.Blues(np.linspace(0.4, 0.9, len(top_fi)))[::-1]
            ax.barh(top_fi["feature"][::-1], top_fi["importance"][::-1], color=clrs[::-1], alpha=0.9)
            ax.set_xlabel("Feature Importance", fontsize=10)
            ax.set_title("XGBoost — Top Feature Importances", fontsize=11, fontweight="bold")
            ax.tick_params(axis="y", labelsize=9)
            ax.set_facecolor("#f8fafc"); fig.patch.set_facecolor("white")
            plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()
            cb = io.StringIO(); fi.to_csv(cb, index=False)
            st.download_button("⬇ Download Feature Importances CSV", cb.getvalue(),
                               "xgb_feature_importance.csv", "text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 3 — SHAP & LIFT
# ══════════════════════════════════════════════════════════════════════════════
with tab3:
    if not st.session_state.model_trained:
        st.info("🔬 Train a model first.")
    else:
        shap_df = st.session_state.shap_importance
        shap_vals = st.session_state.get("shap_vals")
        X_t = st.session_state.get("X_t_shap")
        ldf = st.session_state.lift_df

        if shap_df is not None and not shap_df.empty:
            st.markdown('<div class="section-header">SHAP Global Feature Importance</div>',
                        unsafe_allow_html=True)
            ts_s = shap_df.head(20)
            c1, c2 = st.columns([2, 1])
            with c1:
                fig, ax = plt.subplots(figsize=(9, max(4, len(ts_s) * 0.42)))
                clrs = plt.cm.Reds(np.linspace(0.35, 0.85, len(ts_s)))[::-1]
                ax.barh(ts_s["feature"][::-1], ts_s["mean_abs_shap"][::-1],
                        color=clrs[::-1], alpha=0.9)
                ax.set_xlabel("Mean |SHAP Value|", fontsize=10)
                ax.set_title("SHAP Global Feature Importance", fontsize=11, fontweight="bold")
                ax.tick_params(axis="y", labelsize=9)
                ax.set_facecolor("#f8fafc"); fig.patch.set_facecolor("white")
                plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()
            with c2:
                st.markdown("**Top 10 SHAP Drivers**")
                st.dataframe(
                    shap_df.head(10)[["feature", "mean_abs_shap"]]
                    .rename(columns={"mean_abs_shap": "Mean |SHAP|"})
                    .style.format({"Mean |SHAP|": "{:.5f}"}),
                    use_container_width=True, hide_index=True)
                sc = io.StringIO(); shap_df.to_csv(sc, index=False)
                st.download_button("⬇ SHAP CSV", sc.getvalue(), "shap_importance.csv", "text/csv")

        if shap_vals is not None and X_t is not None and shap_df is not None and not shap_df.empty:
            st.markdown('<div class="section-header">SHAP Beeswarm Plot</div>', unsafe_allow_html=True)
            try:
                fig, ax = plt.subplots(figsize=(10, 5))
                shap.summary_plot(shap_vals, X_t, feature_names=shap_df["feature"].values,
                                  max_display=15, show=False, plot_size=None)
                plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()
            except Exception as e:
                st.warning(f"Beeswarm error: {e}")

        st.markdown('<div class="section-header">Model Discrimination</div>', unsafe_allow_html=True)
        dm1, dm2, dm3 = st.columns(3)
        dm1.metric("GINI", f"{st.session_state.gini:.4f}")
        dm2.metric("KS", f"{st.session_state.ks_stat:.4f}")
        dm3.metric("AUC", f"{st.session_state.model_results['auc']:.4f}")

        if ldf is not None:
            st.markdown('<div class="section-header">Lift / Decile Table</div>', unsafe_allow_html=True)
            lc1, lc2 = st.columns([2, 1])
            with lc1:
                fig, ax = plt.subplots(figsize=(9, 4))
                cl_l = ["#cf222e" if x >= 2 else "#d29922" if x >= 1 else "#1a7f37"
                        for x in ldf["lift"]]
                bars = ax.bar(ldf["decile"].astype(str), ldf["lift"],
                              color=cl_l, alpha=0.85, width=0.6)
                ax.axhline(1.0, color="#656d76", lw=1.5, linestyle="--", label="Baseline")
                for bar, val in zip(bars, ldf["lift"]):
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                            f"{val:.2f}x", ha="center", fontsize=9, fontweight="600")
                ax.set_xlabel("Decile", fontsize=10); ax.set_ylabel("Lift", fontsize=10)
                ax.set_title("Lift by Decile", fontsize=11, fontweight="bold"); ax.legend(fontsize=9)
                ax.set_facecolor("#f8fafc"); fig.patch.set_facecolor("white")
                plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()
            with lc2:
                st.dataframe(
                    ldf[["decile", "total", "defaults", "default_rate", "avg_pd", "lift"]]
                    .style.format({"default_rate": "{:.2%}", "avg_pd": "{:.4f}", "lift": "{:.2f}"}),
                    use_container_width=True, hide_index=True)
                lcc = io.StringIO(); ldf.to_csv(lcc, index=False)
                st.download_button("⬇ Lift CSV", lcc.getvalue(), "lift_decile.csv", "text/csv")

# ══════════════════════════════════════════════════════════════════════════════
# TAB 4 — PREDICT SINGLE
# ══════════════════════════════════════════════════════════════════════════════
with tab4:
    if not st.session_state.model_trained:
        st.info("🔬 Train a model first.")
    else:
        num_feats = st.session_state.numeric_features
        cat_feats = st.session_state.categorical_features
        pipe = st.session_state.pipeline
        shap_df = st.session_state.shap_importance
        threshold = st.session_state.best_threshold

        st.markdown('<div class="section-header">Decision Threshold</div>', unsafe_allow_html=True)
        threshold = st.slider("Adjust threshold for this prediction",
                              0.05, 0.95, float(threshold), 0.05, key="pred_thr")

        st.markdown('<div class="section-header">Enter Customer Data</div>', unsafe_allow_html=True)
        cf, cr_col = st.columns([1, 1], gap="large")
        with cf:
            cv = {}
            if num_feats:
                st.markdown("**Numeric Fields**")
                nc = st.columns(2)
                for i, feat in enumerate(num_feats):
                    with nc[i % 2]:
                        dv = (35.0 if "AGE" in feat.upper()
                              else 700.0 if ("SCORE" in feat.upper() or "CREDIT" in feat.upper())
                              else 45000.0 if "INCOME" in feat.upper()
                              else 8500.0 if ("EMI" in feat.upper() or "INSTALL" in feat.upper())
                              else 36.0 if "TENURE" in feat.upper()
                              else 0.65 if ("RATIO" in feat.upper() or "LTV" in feat.upper())
                              else 200000.0 if ("LOAN" in feat.upper() and "AMOUNT" in feat.upper())
                              else 0.0)
                        cv[feat] = st.number_input(feat, value=dv, key=f"p_{feat}")
            if cat_feats:
                st.markdown("**Categorical Fields**")
                for feat in cat_feats:
                    try:
                        opts = sorted(st.session_state.X_train[feat].dropna().unique().tolist())
                        opts = opts if opts else ["Unknown"]
                    except:
                        opts = ["Unknown"]
                    cv[feat] = st.selectbox(feat, opts, key=f"pc_{feat}")
            pred_btn = st.button("🔍 Analyse This Customer", use_container_width=True)

        with cr_col:
            if pred_btn:
                try:
                    input_df = pd.DataFrame([cv])
                    input_df, _, _ = apply_raw_preprocessing(
                        input_df,
                        binned_cols_input=st.session_state.cfg_binned_cols,
                        force_numeric=st.session_state.cfg_force_numeric,
                        force_cat=st.session_state.cfg_force_cat,
                        cfg_drop_empty=False,
                        cfg_drop_id=False,
                        cfg_remove_leakage=st.session_state.cfg_remove_leakage,
                        leakage_kw=st.session_state.cfg_leakage_kw,
                    )
                    prob = pipe.predict_proba(input_df)[0][1]
                    decision = "REJECTED" if prob >= threshold else "APPROVED"
                    rl = ("Low" if prob < 0.3 else "Medium" if prob < 0.5
                          else "High" if prob < 0.7 else "Very High")
                    rc = "#1a7f37" if prob < 0.3 else "#9a6700" if prob < 0.5 else "#cf222e"

                    if decision == "REJECTED":
                        st.markdown(f"""<div class="verdict-rejected">
                          <div style="font-size:32px;font-weight:700;color:#cf222e">❌ {decision}</div>
                          <div style="font-size:13px;color:#7d2025;margin-top:.4rem">
                            Credit application not recommended</div>
                        </div>""", unsafe_allow_html=True)
                    else:
                        st.markdown(f"""<div class="verdict-approved">
                          <div style="font-size:32px;font-weight:700;color:#1a7f37">✅ {decision}</div>
                          <div style="font-size:13px;color:#064e3b;margin-top:.4rem">
                            Customer qualifies for credit</div>
                        </div>""", unsafe_allow_html=True)

                    st.markdown(f"""<div style="text-align:center;margin:1rem 0">
                      <div style="font-size:44px;font-weight:700;color:{rc};
                          font-family:'IBM Plex Mono',monospace">{prob * 100:.1f}%</div>
                      <div style="font-size:13px;color:#656d76">
                        Probability of Default · <strong>{rl} Risk</strong></div>
                    </div>""", unsafe_allow_html=True)

                    fig, ax = plt.subplots(figsize=(5, 0.6))
                    ax.imshow(np.linspace(0, 1, 300).reshape(1, -1), aspect="auto",
                              cmap="RdYlGn_r", extent=[0, 1, 0, 1])
                    ax.axvline(prob, color="#0d1117", lw=3)
                    ax.axvline(threshold, color="#fff", lw=1.5, linestyle="--", alpha=0.9)
                    ax.set_xlim(0, 1); ax.axis("off")
                    st.pyplot(fig, use_container_width=True); plt.close()
                    st.caption(f"Solid = PD ({prob * 100:.1f}%) · Dashed = threshold ({threshold * 100:.0f}%)")

                    st.markdown('<div class="section-header">SHAP Risk Drivers</div>',
                                unsafe_allow_html=True)
                    if shap_df is not None and not shap_df.empty:
                        for _, row in shap_df.head(8).iterrows():
                            fr = row["feature"]
                            sv = row["mean_abs_shap"]
                            fv = None
                            for key in cv:
                                if fr.startswith(key) or fr == key:
                                    fv = cv[key]; break
                            if fv is None:
                                continue
                            imp = "High" if sv > 0.05 else "Medium" if sv > 0.02 else "Low"
                            vs = f"{fv:.2f}" if isinstance(fv, float) else str(fv)
                            ccc = "reject-card" if decision == "REJECTED" else "approve-card"
                            bcc = "metric-badge-red" if decision == "REJECTED" else "metric-badge-green"
                            st.markdown(f"""<div class="{ccc}">
                              <div style="display:flex;justify-content:space-between">
                                <div><strong>{fr}</strong>
                                  <span class="metric-badge {bcc}">{imp}</span></div>
                                <div style="font-size:12px;color:#656d76">
                                  Value: <strong>{vs}</strong></div>
                              </div>
                              <div style="font-size:12px;color:#656d76;margin-top:.4rem">
                                Mean |SHAP|: <span style="font-family:'IBM Plex Mono',monospace;
                                color:#0969da">{sv:.5f}</span></div>
                            </div>""", unsafe_allow_html=True)

                    st.markdown(f"""<div class="warn-card" style="margin-top:.75rem">
                      <strong>📋 Summary</strong><br>
                      <span style="font-size:13px;color:#656d76">
                        PD: <strong>{prob * 100:.1f}%</strong> ·
                        Threshold: <strong>{threshold * 100:.0f}%</strong> ·
                        Risk: <strong>{rl}</strong> ·
                        Decision: <strong>{decision}</strong></span>
                    </div>""", unsafe_allow_html=True)

                except Exception as e:
                    import traceback
                    st.error(f"Prediction error: {e}")
                    st.code(traceback.format_exc())
            else:
                st.markdown("""<div style="text-align:center;padding:3rem 1rem;color:#656d76">
                  <div style="font-size:36px">🔍</div>
                  <div style="font-size:14px;font-weight:500;color:#0d1117;margin-top:.5rem">
                    Fill in data and click Analyse</div>
                </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 5 — BATCH TEST  (FIXED: applymap → map)
# ══════════════════════════════════════════════════════════════════════════════
with tab5:
    if not st.session_state.model_trained:
        st.info("🔬 Train a model first to enable batch testing.")
    else:
        st.markdown('<div class="section-header">Upload New Test Data</div>', unsafe_allow_html=True)
        st.markdown(
            "Upload a new Excel or CSV with the same columns as training. "
            "A `Default` column is optional — if present, actual vs predicted performance will be shown.")

        batch_file = st.file_uploader("Drop test data here", type=["xlsx", "xls", "csv"],
                                      key="batch_uploader")
        batch_threshold = st.slider("Batch Decision Threshold", 0.05, 0.95,
                                    float(st.session_state.best_threshold), 0.05, key="batch_thr")

        with st.expander("ℹ️ Preprocessing applied to batch data (inherited from training)",
                         expanded=False):
            st.markdown(f"**Binned columns → midpoint:** `{st.session_state.cfg_binned_cols or '(none)'}`")
            st.markdown(f"**Force numeric:** `{st.session_state.cfg_force_numeric or '(none)'}`")
            st.markdown(f"**Force categorical:** `{st.session_state.cfg_force_cat or '(none)'}`")
            st.markdown(f"**Leakage keywords removed:** `{st.session_state.cfg_leakage_kw or '(none)'}`")
            st.caption("These settings are automatically inherited from what you used during training.")

        df_batch = None
        if batch_file:
            try:
                batch_file.seek(0)
                df_batch = (pd.read_csv(batch_file)
                            if batch_file.name.endswith(".csv")
                            else pd.read_excel(batch_file))
                st.success(f"📄 **{batch_file.name}** — {len(df_batch):,} rows · "
                           f"{len(df_batch.columns)} columns")
                st.dataframe(df_batch.head(5), use_container_width=True)
            except Exception as e:
                st.error(f"Read error: {e}")
                df_batch = None

            if df_batch is not None and st.button("▶ Run Batch Prediction", use_container_width=True):
                try:
                    pipe = st.session_state.pipeline
                    has_actual = "Default" in df_batch.columns
                    y_actual = df_batch["Default"].astype(int).values if has_actual else None
                    X_batch = df_batch.drop(columns=["Default"], errors="ignore")

                    with st.spinner("Preprocessing batch data..."):
                        X_batch, _, _ = apply_raw_preprocessing(
                            X_batch,
                            binned_cols_input=st.session_state.cfg_binned_cols,
                            force_numeric=st.session_state.cfg_force_numeric,
                            force_cat=st.session_state.cfg_force_cat,
                            cfg_drop_empty=st.session_state.cfg_drop_empty,
                            cfg_drop_id=st.session_state.cfg_drop_id,
                            cfg_remove_leakage=st.session_state.cfg_remove_leakage,
                            leakage_kw=st.session_state.cfg_leakage_kw,
                        )

                    with st.spinner("Scoring batch..."):
                        probs = pipe.predict_proba(X_batch)[:, 1]

                    decisions = ["REJECTED" if p >= batch_threshold else "APPROVED" for p in probs]
                    risk_buckets = ["Very High" if p >= 0.7 else "High" if p >= 0.5
                                    else "Medium" if p >= 0.3 else "Low" for p in probs]

                    result_df = df_batch.copy()
                    result_df.insert(0, "Decision", decisions)
                    result_df.insert(1, "PD_Score_%", np.round(probs * 100, 2))
                    result_df.insert(2, "Risk_Bucket", risk_buckets)
                    if has_actual:
                        result_df.insert(3, "Actual_Default", y_actual)
                        result_df.insert(4, "Correct",
                                         (np.array(decisions) == "REJECTED") == (y_actual == 1))

                    st.markdown('<div class="section-header">Batch Summary</div>',
                                unsafe_allow_html=True)
                    s1, s2, s3, s4, s5 = st.columns(5)
                    s1.metric("Total", f"{len(result_df):,}")
                    s2.metric("Approved", f"{(result_df['Decision'] == 'APPROVED').sum():,}")
                    s3.metric("Rejected", f"{(result_df['Decision'] == 'REJECTED').sum():,}")
                    s4.metric("Avg PD", f"{probs.mean() * 100:.1f}%")
                    s5.metric("Rejection %", f"{(result_df['Decision'] == 'REJECTED').mean():.1%}")

                    bc1, bc2 = st.columns([2, 1])
                    with bc1:
                        rb = result_df["Risk_Bucket"].value_counts().reindex(
                            ["Low", "Medium", "High", "Very High"], fill_value=0)
                        fig, ax = plt.subplots(figsize=(8, 3.5))
                        bars = ax.bar(rb.index, rb.values,
                                      color=["#1a7f37", "#9a6700", "#cf222e", "#7d2025"],
                                      alpha=0.85, width=0.5)
                        for bar, val in zip(bars, rb.values):
                            ax.text(bar.get_x() + bar.get_width() / 2,
                                    bar.get_height() + 0.5, f"{val:,}",
                                    ha="center", fontsize=11, fontweight="600")
                        ax.set_xlabel("Risk Bucket", fontsize=10); ax.set_ylabel("Count", fontsize=10)
                        ax.set_title("Customers by Risk Bucket", fontsize=11, fontweight="bold")
                        ax.set_facecolor("#f8fafc"); fig.patch.set_facecolor("white")
                        plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()
                    with bc2:
                        st.dataframe(
                            rb.reset_index().rename(columns={"Risk_Bucket": "Bucket", "count": "Count"}),
                            use_container_width=True, hide_index=True)

                    fig, ax = plt.subplots(figsize=(10, 3))
                    ax.hist(probs * 100, bins=50, color="#0969da", alpha=0.75,
                            edgecolor="white", lw=0.3)
                    ax.axvline(batch_threshold * 100, color="#cf222e", lw=2, linestyle="--",
                               label=f"Threshold {batch_threshold * 100:.0f}%")
                    ax.set_xlabel("PD Score (%)", fontsize=10); ax.set_ylabel("Count", fontsize=10)
                    ax.set_title("PD Score Distribution", fontsize=11, fontweight="bold")
                    ax.legend(fontsize=9); ax.set_facecolor("#f8fafc"); fig.patch.set_facecolor("white")
                    plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()

                    if has_actual:
                        st.markdown('<div class="section-header">Performance on New Data</div>',
                                    unsafe_allow_html=True)
                        b_auc = roc_auc_score(y_actual, probs)
                        b_gini = 2 * b_auc - 1
                        b_ks = ks_statistic(y_actual, probs)
                        bm1, bm2, bm3, bm4 = st.columns(4)
                        bm1.metric("AUC", f"{b_auc:.4f}")
                        bm2.metric("GINI", f"{b_gini:.4f}")
                        bm3.metric("KS", f"{b_ks:.4f}")
                        bm4.metric("Accuracy", f"{result_df['Correct'].mean():.1%}")

                    st.markdown('<div class="section-header">Full Results Table</div>',
                                unsafe_allow_html=True)

                    # ── FIX: use .map() instead of deprecated .applymap() ────
                    def hl_decision(v):
                        if v == "REJECTED":
                            return "background-color:#ffebe9;color:#cf222e;font-weight:600"
                        elif v == "APPROVED":
                            return "background-color:#dafbe1;color:#1a7f37;font-weight:600"
                        return ""

                    def hl_risk(v):
                        return {
                            "Very High": "background-color:#ffebe9;color:#7d2025",
                            "High":      "background-color:#fff1e0;color:#9a6700",
                            "Medium":    "background-color:#fff8c5;color:#9a6700",
                            "Low":       "background-color:#dafbe1;color:#1a7f37",
                        }.get(v, "")

                    st.dataframe(
                        result_df.style
                        .map(hl_decision, subset=["Decision"])
                        .map(hl_risk, subset=["Risk_Bucket"])
                        .format({"PD_Score_%": "{:.2f}"}),
                        use_container_width=True, hide_index=True)

                    co = io.StringIO(); result_df.to_csv(co, index=False)
                    st.download_button(
                        "⬇ Download Results CSV", co.getvalue(),
                        f"batch_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                        "text/csv", use_container_width=True)

                except Exception as e:
                    import traceback
                    st.error(f"Batch error: {e}")
                    st.code(traceback.format_exc())
        else:
            st.markdown("""<div style="text-align:center;padding:3rem;color:#656d76">
              <div style="font-size:48px">📦</div>
              <div style="font-size:14px;margin-top:.5rem;font-weight:500;color:#0d1117">
                Upload a test file to score a full portfolio</div>
            </div>""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# TAB 6 — DATA EXPLORER
# ══════════════════════════════════════════════════════════════════════════════
with tab6:
    if not st.session_state.model_trained:
        st.info("🔬 Train a model first.")
    else:
        shape = st.session_state.df_shape
        st.markdown('<div class="section-header">Dataset Overview</div>', unsafe_allow_html=True)
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Total Rows", f"{shape[0]:,}")
        d2.metric("Total Columns", f"{shape[1]:,}")
        d3.metric("Numeric Features", len(st.session_state.numeric_features))
        d4.metric("Categorical Features", len(st.session_state.categorical_features))

        cols_df = st.session_state.cols_df
        if cols_df is not None:
            st.markdown('<div class="section-header">Missing Value Analysis</div>',
                        unsafe_allow_html=True)
            show = cols_df[cols_df["missing_pct"] > 0].sort_values("missing_pct", ascending=False)
            if not show.empty:
                fig, ax = plt.subplots(figsize=(10, max(3, len(show.head(20)) * 0.4)))
                ax.barh(show.head(20)["column"], show.head(20)["missing_pct"],
                        color="#0969da", alpha=0.8)
                ax.set_xlabel("Missing %", fontsize=10)
                ax.set_title("Columns by Missing %", fontsize=11, fontweight="bold")
                ax.set_facecolor("#f8fafc"); fig.patch.set_facecolor("white"); ax.tick_params(labelsize=9)
                plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()
                st.dataframe(
                    cols_df.style.format({"missing_pct": "{:.1f}%", "missing_count": "{:,}"}),
                    use_container_width=True, hide_index=True)
            else:
                st.success("✅ No missing values!")

        fc1, fc2 = st.columns(2)
        with fc1:
            st.markdown("**Numeric Features**")
            st.dataframe(pd.DataFrame({"Feature": st.session_state.numeric_features}),
                         use_container_width=True, hide_index=True)
        with fc2:
            st.markdown("**Categorical Features**")
            st.dataframe(pd.DataFrame({"Feature": st.session_state.categorical_features}),
                         use_container_width=True, hide_index=True)

        y_tr = st.session_state.y_train
        y_te = st.session_state.y_test
        if y_tr is not None:
            st.markdown('<div class="section-header">Target Distribution</div>',
                        unsafe_allow_html=True)
            ta, tb = st.columns(2)
            with ta:
                fig, axes = plt.subplots(1, 2, figsize=(7, 3))
                for ax, (sy, title) in zip(axes, [(y_tr, "Train"), (y_te, "Test")]):
                    counts = sy.value_counts().sort_index()
                    ax.bar(["Good (0)", "Default (1)"], counts.values,
                           color=["#1a7f37", "#cf222e"], alpha=0.85, width=0.5)
                    ax.set_title(f"{title} Set", fontsize=11, fontweight="bold")
                    ax.set_ylabel("Count", fontsize=9); ax.tick_params(labelsize=9)
                    for bar, val in zip(ax.patches, counts.values):
                        ax.text(bar.get_x() + bar.get_width() / 2,
                                bar.get_height() + 0.5, f"{val:,}",
                                ha="center", fontsize=9)
                    ax.set_facecolor("#f8fafc"); fig.patch.set_facecolor("white")
                plt.tight_layout(); st.pyplot(fig, use_container_width=True); plt.close()
            with tb:
                tm1, tm2 = st.columns(2)
                tm1.metric("Train Default Rate", f"{y_tr.mean():.2%}")
                tm2.metric("Test Default Rate", f"{y_te.mean():.2%}")
                tm1.metric("Train Size", f"{len(y_tr):,}")
                tm2.metric("Test Size", f"{len(y_te):,}")
