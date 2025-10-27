# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
from pathlib import Path

# ML & explanation
import shap
import matplotlib.pyplot as plt

# --- Config (edit if your filenames differ) ---
PIPELINE_PATH = "model_pipeline.pkl"
XGB_MODEL_PATH = "pipline_xgb.joblib"
META_PATH = "model_meta.json"
SHAP_BACKGROUND_PATH = "shap_background.npy"
# ------------------------------------------------

st.set_page_config(page_title="Loan Overdue Prediction", layout="wide")
st.title("Loan Overdue Predictor")

# st.markdown(
#     "Enter inputs and click **Predict**. Features colored **red** increase the chance of overdue; **green** decrease it; **gray** do not contribute. "
#     "Percentages show relative contribution magnitude. The new column shows the absolute probability contribution (these values add up to the predicted probability)."
# )

# ---------- Helpers ----------
def load_joblib(path):
    return joblib.load(path) if os.path.exists(path) else None

def load_json(path):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None

def infer_feature_names(pipeline, meta):
    if meta and "feature_names" in meta:
        return meta["feature_names"]
    # try pipeline.feature_names_in_ or ColumnTransformer internals
    try:
        if hasattr(pipeline, "feature_names_in_"):
            return list(pipeline.feature_names_in_)
        # If pipeline is sklearn Pipeline, try to find preprocessor step
        if hasattr(pipeline, "named_steps"):
            for step in pipeline.named_steps.values():
                if hasattr(step, "feature_names_in_"):
                    return list(step.feature_names_in_)
    except Exception:
        pass
    return None


def build_inputs(features, meta):
    inputs = {}
    feature_types = meta.get("feature_types", {}) if meta else {}
    categories = meta.get("categories", {}) if meta else {}

    st.header("📥 Input data")

    # Define numeric limits (min, max). Set None for no max.
    limits = {
        "age": (18, 70),
        "Total_Income": (0, None),
        "amount_disbursed": (1, None),
        "TD_balance": (0, None)
    }

    with st.form("input_form"):
        for feat in features:
            ftype = feature_types.get(feat)
            opts = categories.get(feat)
            # If categorical options provided, show selectbox
            if opts:
                val = st.selectbox(f"{feat}", options=opts, key=f"input_{feat}")
                inputs[feat] = val
            elif ftype == "categorical":
                val = st.text_input(f"{feat} (categorical)", key=f"input_{feat}")
                inputs[feat] = val
            else:
                # numeric handling with visible limits when present
                lo, hi = limits.get(feat, (None, None))
                label = feat
                if lo is not None and hi is not None:
                    label = f"{feat} ({lo}–{hi})"
                elif lo is not None and hi is None:
                    label = f"{feat} (≥ {lo})"
                elif lo is None and hi is not None:
                    label = f"{feat} (≤ {hi})"

                # choose default value: try to use median from meta sample if available, else use lo or 0
                default_val = None
                sample_values = meta.get("sample_values", {}) if meta else {}
                if feat in sample_values:
                    try:
                        default_val = sample_values[feat]
                    except:
                        default_val = None

                try:
                    if lo is not None and hi is not None:
                        # both bounds
                        if isinstance(lo, int) and isinstance(hi, int):
                            d = int(default_val) if default_val is not None else int(lo)
                            val = st.number_input(label, min_value=int(lo), max_value=int(hi), value=d, key=f"input_{feat}")
                        else:
                            d = float(default_val) if default_val is not None else float(lo)
                            val = st.number_input(label, min_value=float(lo), max_value=float(hi), value=d, key=f"input_{feat}")
                    elif lo is not None and hi is None:
                        if isinstance(lo, int):
                            d = int(default_val) if default_val is not None else int(lo)
                            val = st.number_input(label, min_value=int(lo), value=d, key=f"input_{feat}")
                        else:
                            d = float(default_val) if default_val is not None else float(lo)
                            val = st.number_input(label, min_value=float(lo), value=d, key=f"input_{feat}")
                    elif lo is None and hi is not None:
                        if isinstance(hi, int):
                            d = int(default_val) if default_val is not None else 0
                            val = st.number_input(label, max_value=int(hi), value=d, key=f"input_{feat}")
                        else:
                            d = float(default_val) if default_val is not None else 0.0
                            val = st.number_input(label, max_value=float(hi), value=d, key=f"input_{feat}")
                    else:
                        # no limits
                        d = default_val if default_val is not None else 0.0
                        try:
                            val = st.number_input(label, value=float(d), key=f"input_{feat}")
                        except Exception:
                            val = st.text_input(label, key=f"input_{feat}")
                    inputs[feat] = val
                except Exception:
                    # fallback to text input
                    v = st.text_input(f"{feat}", key=f"input_{feat}")
                    try:
                        inputs[feat] = float(v)
                    except:
                        inputs[feat] = v
        submitted = st.form_submit_button("Predict")
    return inputs, submitted

def preprocess_input(input_dict, pipeline):
    X = pd.DataFrame([input_dict])
    if pipeline is not None:
        try:
            X_trans = pipeline.transform(X)
            return X, X_trans
        except Exception as e:
            st.warning(f"Pipeline.transform failed: {e}. Falling back to raw values.")
            return X, np.asarray(X)
    else:
        return X, np.asarray(X)

def compute_shap(model, X_trans, background=None):
    X_np = np.asarray(X_trans).reshape(1, -1)
    try:
        explainer = shap.Explainer(model, background) if background is not None else shap.Explainer(model)
        sv = explainer(X_np)
        # shap values: shape (1, n_features) or (n_features,)
        vals = np.array(sv.values).reshape(-1)
        # try get base value if available
        base_value = None
        try:
            base_val = sv.base_values
            if isinstance(base_val, np.ndarray):
                base_value = float(np.array(base_val).reshape(-1)[0])
            else:
                base_value = float(base_val)
        except Exception:
            base_value = None
        return vals, base_value, False
    except Exception as e:
        st.info(f"")
        # fallback for tree model: try feature_importances_ with sign estimation by perturbation
        try:
            fi = getattr(model, "feature_importances_", None)
            if fi is not None:
                fi = np.asarray(fi).flatten()
                base_prob = model.predict_proba(X_np)[0,1] if hasattr(model, "predict_proba") else None
                signs = []
                eps = 1e-4
                for i in range(X_np.shape[1]):
                    Xp = X_np.copy()
                    Xp[0,i] = Xp[0,i] + eps
                    try:
                        p = model.predict_proba(Xp)[0,1] if hasattr(model, "predict_proba") else model.predict(Xp)[0]
                        diff = p - base_prob if base_prob is not None else 0.0
                        signs.append(np.sign(diff) if diff != 0 else 1.0)
                    except:
                        signs.append(1.0)
                shap_like = fi * np.array(signs) * np.abs(X_np.flatten())
                return shap_like, None, True
        except Exception:
            pass
    # last resort zeros
    return np.zeros(X_np.shape[1]), None, True

def map_shap_to_original(shap_vals, pipeline, original_features):
    """
    Try to aggregate shap values (which correspond to transformed features) back to original_features.
    Heuristics:
      - If pipeline is a sklearn Pipeline with ColumnTransformer named 'preproc' (or first step),
        and its transformers_ contain transformers with get_feature_names_out, use those to map.
      - If lengths match, assume 1-to-1.
      - Else evenly aggregate.
    """
    if shap_vals is None:
        return np.zeros(len(original_features))

    vals = np.asarray(shap_vals).flatten()
    # 1-to-1 mapping
    if len(vals) == len(original_features):
        return vals

    # try to extract transformed feature names from pipeline
    try:
        # find a ColumnTransformer inside pipeline
        from sklearn.compose import ColumnTransformer
        ct = None
        if pipeline is not None:
            if hasattr(pipeline, "named_steps"):
                for step in pipeline.named_steps.values():
                    if isinstance(step, ColumnTransformer):
                        ct = step
                        break
            # sometimes pipeline itself is ColumnTransformer
            if isinstance(pipeline, ColumnTransformer):
                ct = pipeline

        if ct is not None:
            transformed_names = []
            for name, transformer, cols in ct.transformers_:
                if name == "remainder" and transformer == "drop":
                    continue
                # get output names
                try:
                    # many transformers support get_feature_names_out
                    out = transformer.get_feature_names_out(cols)
                    # If returns numpy array of names, convert
                    out = [str(o) for o in out]
                except Exception:
                    # fallback to original column names
                    if isinstance(cols, (list, tuple, np.ndarray)):
                        out = [str(c) for c in cols]
                    else:
                        out = [str(cols)]
                transformed_names.extend(out)
            # If length matches, map by checking which transformed names contain original feature name
            if len(transformed_names) == len(vals):
                mapping = {f: 0.0 for f in original_features}
                for i, tname in enumerate(transformed_names):
                    assigned = None
                    for feat in original_features:
                        if feat in tname:
                            assigned = feat
                            break
                    if assigned is None:
                        # try first token
                        token = tname.split("_")[0]
                        assigned = token if token in original_features else original_features[0]
                    mapping[assigned] += vals[i]
                return np.array([mapping[f] for f in original_features])
    except Exception:
        pass

    # fallback: evenly aggregate contiguous chunks
    n = len(vals)
    m = len(original_features)
    ratio = n / m
    agg = []
    for i in range(m):
        s = int(round(i * ratio))
        e = int(round((i + 1) * ratio))
        if e <= s:
            e = s + 1
        agg.append(np.sum(vals[s:e]))
    return np.array(agg)

def format_pct(x):
    return f"{x:.1f}%"

# ---------- Load artifacts ----------
pipeline = load_joblib(PIPELINE_PATH)
xgb_model = load_joblib(XGB_MODEL_PATH)
meta = load_json(META_PATH)

# Determine feature names
features = infer_feature_names(pipeline, meta)
if features is None:
    st.error("Could not determine feature list. Ensure 'model_meta.json' exists with 'feature_names' or pipeline exposes feature names.")
    st.stop()

# Build inputs
inputs_dict, clicked = build_inputs(features, meta)


# Predict
if clicked:
    st.write("### 🔎 Prediction")
    raw_X, X_trans = preprocess_input(inputs_dict, pipeline)

    if xgb_model is None:
        st.error(f"XGBoost model file not found at {XGB_MODEL_PATH}.")
        st.stop()

    # Ensure X_trans is a 2D numpy array
    X_t = np.asarray(X_trans).reshape(1, -1)
    try:
        proba = float(xgb_model.predict_proba(X_t)[0,1]) if hasattr(xgb_model, "predict_proba") else float(xgb_model.predict(X_t)[0])
    except Exception as e:
        st.error(f"Model prediction failed: {e}")
        st.stop()
    pred = 1 if proba >= 0.5 else 0

    col1, col2 = st.columns([1,2])
    with col1:
        st.metric("Predicted: Has overdue?", "Overdue" if pred == 1 else "Not overdue")
        st.write(f"Probability (overdue): **{proba:.4f}**")

    # Load background for SHAP if available
    background = None
    if os.path.exists(SHAP_BACKGROUND_PATH):
        try:
            background = np.load(SHAP_BACKGROUND_PATH)
        except Exception:
            background = None

    shap_vals, base_value, approx_flag = compute_shap(xgb_model, X_t if background is None else X_t, background=background)
    # Map shap values back to original features
    shap_per_feature = map_shap_to_original(shap_vals, pipeline, features)

    # Compute percentages (based on absolute magnitudes)
    total = shap_per_feature.sum() if shap_per_feature.sum() > 0 else 1.0
    pct = 100.0 * shap_per_feature / total

    # Compute probability contribution column that sums to the predicted probability.
    # We allocate the predicted probability according to each feature's absolute share:
    prob_contrib = (shap_per_feature / total) * proba
    # Ensure numeric safe
    prob_contrib = np.nan_to_num(prob_contrib)

    # Render badges
    def color_badge(name, val, pct_val, input_val, prob_val):
        color = "#ccffcc" if val < 0.00001 else "#ffcccc" 
        text_color = "#004400" if val < 0.00001 else "#660000" 
        arrow = "▲" if val > 0.00001 else "▼"
        pct_text = format_pct(pct_val)
        prob_text = f"{prob_val:.4f}"
        return f"""
            <div style="display:flex; align-items:center; margin:6px 0;">
              <div style="min-width:220px; padding:8px; border-radius:8px; background:{color}; color:{text_color}; font-weight:600;">
                {name} {arrow}
              </div>
              <div style="min-width:80px; padding:8px; margin-left:8px; border-radius:8px; background:#f7f7f7; text-align:center;">
                {pct_text}
              </div>
              <div style="min-width:120px; padding:8px; margin-left:8px; border-radius:8px; background:#f0f0f0; text-align:center;">
                {prob_text}
              </div>
              <div style="margin-left:12px; color:#444; font-size:0.95em;">
                value: <b>{input_val}</b>
              </div>
            </div>
        """

    html_list = ""
    for i, feat in enumerate(features):
        in_val = inputs_dict.get(feat, "")
        v = float(shap_per_feature[i]) if i < len(shap_per_feature) else 0.0
        p = float(pct[i]) if i < len(pct) else 0.0
        pc = float(prob_contrib[i]) if i < len(prob_contrib) else 0.0
        html_list += color_badge(feat, v, p, in_val, pc)

    st.markdown("### Feature contributions")
    st.markdown("<div style='margin-bottom:8px; font-weight:600; color:#333;'>(features • percent share • probability contribution • input value)</div>", unsafe_allow_html=True)
    st.markdown(html_list, unsafe_allow_html=True)

    # Show a small table with pct, signed contribution and probability contribution
    contrib_df = pd.DataFrame({
        "feature": features,
        "signed_contribution": shap_per_feature,
        "pct_contribution": pct,
        "prob_contribution": prob_contrib
    }).sort_values("pct_contribution", ascending=False)
    st.write("Top contributions (by percent share):")
    # reset index for nicer display
    st.dataframe(contrib_df.head(30).reset_index(drop=True))

    # Verify sum of probability contributions (display sanity check)
    st.write(f"Sum of probability contributions: **{contrib_df['prob_contribution'].sum():.6f}** (predicted: {proba:.6f})")

    # SHAP bar chart (best-effort)
    try:
        st.write("SHAP bar (approx):")
        top = contrib_df.head(10).iloc[::-1]
        fig, ax = plt.subplots(figsize=(8, max(3, 0.3 * len(top))))
        ax.barh(top["feature"], np.abs(top["signed_contribution"]))
        ax.set_xlabel("Absolute contribution (approx)")
        st.pyplot(fig)
    except Exception as e:
        st.info(f"Could not draw SHAP bar chart: {e}")

    # # Show training metrics if available in meta
    # if meta and "metrics" in meta:
    #     st.write("---")
    #     st.subheader("Model evaluation metrics (from training)")
    #     metrics = meta["metrics"]
    #     # Show only XGBoost metrics if present
    #     xgb_metrics = metrics.get("XGBoost", metrics.get("pipline_xgb", metrics))
    #     try:
    #         st.table(pd.DataFrame({"metric": list(xgb_metrics.keys()), "value": list(xgb_metrics.values())}))
    #     except Exception:
    #         st.write(metrics)


