# -*- coding: utf-8 -*-
"""
Streamlit web app for the final 13-feature CAD phenotype projection classifier.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import altair as alt
import joblib
import pandas as pd
import streamlit as st

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------
DEFAULT_BASE_DIR = os.environ.get(
    "MODEL_OUTPUT_DIR",
    "Analysis_Output_Final_v8_Enhanced_Top13_Full_36_60",
)
DEFAULT_ARTIFACT_DIR = Path(DEFAULT_BASE_DIR) / "Artifacts"
DEFAULT_MODEL_FILE = DEFAULT_ARTIFACT_DIR / "final_projection_model.joblib"
DEFAULT_META_FILE = DEFAULT_ARTIFACT_DIR / "final_projection_model_meta.json"

MODEL_FILE = Path(os.environ.get("CAD_MODEL_FILE", str(DEFAULT_MODEL_FILE)))
META_FILE = Path(os.environ.get("CAD_META_FILE", str(DEFAULT_META_FILE)))

st.set_page_config(
    page_title="CAD Phenotype Calculator",
    page_icon="🫀",
    layout="wide",
)

# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
@st.cache_resource
def load_model_and_meta(model_file: str, meta_file: str) -> Tuple[Any, Dict[str, Any]]:
    model = joblib.load(model_file)
    with open(meta_file, "r", encoding="utf-8") as f:
        meta = json.load(f)
    return model, meta


def format_cluster_name(cid: Any) -> str:
    cid = int(cid)
    if cid == 1:
        return "Cluster 1 (Mild-Disease Phenotype)"
    if cid == 2:
        return "Cluster 2 (Metabolic-Driven Phenotype)"
    if cid == 3:
        return "Cluster 3 (Advanced Atherosclerotic Phenotype)"
    return f"Cluster {cid}"


def cluster_color(cid: Any) -> str:
    cid = int(cid)
    color_map = {
        1: "#E64B35",  # red
        2: "#4DBBD5",  # blue
        3: "#00A087",  # green
    }
    return color_map.get(cid, "#4DBBD5")


def cluster_box_html(cid: Any) -> str:
    cid = int(cid)
    title = format_cluster_name(cid)
    color = cluster_color(cid)
    return f"""
    <div style="
        border-left: 8px solid {color};
        background-color: rgba(0,0,0,0.03);
        padding: 18px 18px 14px 18px;
        border-radius: 10px;
        margin-bottom: 12px;
    ">
        <div style="font-size: 14px; font-weight: 600; color: #555; margin-bottom: 6px;">
            Predicted phenotype
        </div>
        <div style="font-size: 28px; font-weight: 700; color: {color}; line-height: 1.2;">
            {title}
        </div>
    </div>
    """


def get_risk_prompt(cluster_id: Any) -> str:
    cid = int(cluster_id)
    if cid == 1:
        return (
            "🔴 **Interpretation:** This patient is most consistent with "
            "**Cluster 1 (Mild-Disease Phenotype)**, characterized by relatively "
            "low plaque burden, preserved perfusion, and near-normal CT-derived "
            "coronary physiology, corresponding to a comparatively favorable risk profile."
        )
    if cid == 2:
        return (
            "🔵 **Interpretation:** This patient is most consistent with "
             "**Cluster 2 (Metabolic-Driven Phenotype)**, characterized by "
            "prominent metabolic abnormality, moderate plaque burden, and downstream "
            "functional impairment. This pattern suggests a phenotype in which "
            "cardiometabolic vulnerability and early ischemic disturbance may "
            "contribute to clinical risk."
        )
    if cid == 3:
        return (
            "🟢 **Interpretation:** This patient is most consistent with "
            "**Cluster 3 (Advanced Atherosclerotic Phenotype)**, characterized by "
            "high total and low-attenuation plaque burden, greater physiologic "
            "impairment, and the highest overall risk profile among the three phenotypes."
        )
    return "Interpret the predicted phenotype in the context of the full clinical presentation."


def infer_default_input_spec(features: List[str]) -> Dict[str, Any]:
    numeric_defaults = {
        "TPV": 120.0,
        "LAPV": 10.0,
        "CT-FFR_LAD": 0.85,
        "CT-FFR_LCx": 0.88,
        "CT-FFR_RCA": 0.88,
        "LAD_MBF": 110.0,
        "LAD_PCBV": 45.0,
        "RCA_PCBV": 45.0,
        "LAD_TTP": 6.0,
        "IMV": 5.0,
        "TC": 4.5,
        "FG": 5.5,
        "HbA1c": 5.8,
        "total_cholesterol": 4.5,
        "fasting_glucose": 5.5,
    }
    defaults = {feat: float(numeric_defaults.get(feat, 0.0)) for feat in features}
    return {
        "defaults": defaults,
        "numeric_features": list(features),
        "categorical_choices": {},
    }


def get_input_spec(meta: Dict[str, Any]) -> Dict[str, Any]:
    features = meta.get("features", [])
    input_spec = meta.get("input_spec")
    if isinstance(input_spec, dict):
        return input_spec
    return infer_default_input_spec(features)


# -----------------------------------------------------------------------------
# Input grouping + labels
# -----------------------------------------------------------------------------
def _normalize_feature_name(name: str) -> str:
    return (
        str(name)
        .strip()
        .lower()
        .replace(" ", "")
        .replace("-", "")
        .replace("_", "")
        .replace("(", "")
        .replace(")", "")
        .replace("%", "percentage")
    )


def feature_label_map() -> Dict[str, str]:
    return {
        # Plaque
        "TPV": "Total plaque volume, mm3",
        "whole lesion volume": "Total plaque volume, mm3",
        "total plaque volume": "Total plaque volume, mm3",
        "LAPV": "Low-attenuation plaque volume, mm3",
        "low attenuation volume": "Low-attenuation plaque volume, mm3",
        "low attenuation plaque volume": "Low-attenuation plaque volume, mm3",

        # CT-FFR
        "CT-FFR_LAD": "CT-FFR (LAD)",
        "CT-FFR_LCx": "CT-FFR (LCx)",
        "CT-FFR_RCA": "CT-FFR (RCA)",
        "CT-FFR-LAD": "CT-FFR (LAD)",
        "CT-FFR-LcX": "CT-FFR (LCx)",
        "CT-FFR-LCX": "CT-FFR (LCx)",
        "CT-FFR-RCA": "CT-FFR (RCA)",

        # CT-MPI
        "LAD_MBF": "Myocardial blood flow (LAD), mL/100 mL/min",
        "LAD_PCBV": "Perfused capillary blood volume (LAD), mL/100mL",
        "RCA_PCBV": "Perfused capillary blood volume (RCA), mL/100mL",
        "LAD_TTP": "Time-to-peak (LAD), s",
        "IMV": "Ischemic myocardial volume percentage, %",
        "Myocardial blood flow (LAD)": "Myocardial blood flow (LAD), , mL/100 mL/min",
        "Perfused capillary blood volume (LAD)": "Perfused capillary blood volume (LAD), mL/100mL",
        "Perfused capillary blood volume (RCA)": "Perfused capillary blood volume (RCA), mL/100mL",
        "Time-to-peak (LAD)": "Time-to-peak (LAD), s",
        "Ischemic myocardial volume percentage": "Ischemic myocardial volume percentage, %",

        # Labs
        "TC": "Total cholesterol, mmol/L",
        "total_cholesterol": "Total cholesterol, mmol/L",
        "Total cholesterol": "Total cholesterol, mmol/L",
        "FG": "Fasting glucose,mmol/L",
        "fasting_glucose": "Fasting glucose, mmol/L",
        "Fasting glucose": "Fasting glucose, mmol/L",
        "HbA1c": "HbA1c, %",
    }


def categorize_features(features: List[str]) -> Dict[str, List[str]]:
    groups = {
        "Laboratory tests": [],
        "AI-based quantitative plaque burden": [],
        "AI-based CT-MPI parameters and CT-FFR": [],
        "Other inputs": [],
    }

    for feat in features:
        n = _normalize_feature_name(feat)

        if n in {
            "tc", "totalcholesterol", "totalcholesterol",
            "fg", "fastingglucose",
            "hba1c"
        }:
            groups["Laboratory tests"].append(feat)

        elif n in {
            "tpv", "wholelesionvolume", "totalplaquevolume",
            "lapv", "lowattenuationvolume", "lowattenuationplaquevolume"
        }:
            groups["AI-based quantitative plaque burden"].append(feat)

        elif (
            "ctffr" in n
            or "mbf" in n
            or "pcbv" in n
            or "ttp" in n
            or n in {
                "imv",
                "myocardialbloodflowlad",
                "perfusedcapillarybloodvolumelad",
                "perfusedcapillarybloodvolumerca",
                "timetopeaklad",
                "ischemicmyocardialvolumepercentage",
            }
        ):
            groups["AI-based CT-MPI parameters and CT-FFR"].append(feat)

        else:
            groups["Other inputs"].append(feat)

    return groups


def render_feature_inputs(
    feature_list: List[str],
    defaults: Dict[str, Any],
    numeric_features: set,
    categorical_choices: Dict[str, List[Any]],
    labels: Dict[str, str],
    prefix: str,
    n_cols: int = 3,
) -> Dict[str, Any]:
    data: Dict[str, Any] = {}
    cols = st.columns(n_cols)

    for idx, feat in enumerate(feature_list):
        with cols[idx % n_cols]:
            label = labels.get(feat, feat)

            if feat in categorical_choices and categorical_choices[feat]:
                options = list(categorical_choices[feat])
                default_val = str(defaults.get(feat, options[0]))
                try:
                    default_idx = options.index(default_val)
                except ValueError:
                    default_idx = 0

                val = st.selectbox(
                    label,
                    options=options,
                    index=default_idx,
                    key=f"{prefix}_{feat}",
                )
                data[feat] = val

            elif feat in numeric_features:
                val = st.number_input(
                    label,
                    value=float(defaults.get(feat, 0.0)),
                    format="%.3f",
                    key=f"{prefix}_{feat}",
                )
                data[feat] = float(val)

            else:
                val = st.text_input(
                    label,
                    value=str(defaults.get(feat, "")),
                    key=f"{prefix}_{feat}",
                )
                try:
                    data[feat] = float(val)
                except Exception:
                    data[feat] = val

    return data


def build_input_df(meta: Dict[str, Any], prefix: str) -> pd.DataFrame:
    features = meta["features"]
    input_spec = get_input_spec(meta)
    defaults = input_spec.get("defaults", {})
    numeric_features = set(input_spec.get("numeric_features", features))
    categorical_choices = input_spec.get("categorical_choices", {})
    labels = feature_label_map()

    grouped = categorize_features(features)
    data: Dict[str, Any] = {}

    st.markdown("#### Input variables")
    st.caption(
        "Enter the final phenotyping inputs required by the externally applicable "
        "13-feature projection classifier."
    )

    # 1. Laboratory tests
    if grouped["Laboratory tests"]:
        st.markdown("### 1. Laboratory tests")
        data.update(
            render_feature_inputs(
                grouped["Laboratory tests"],
                defaults,
                numeric_features,
                categorical_choices,
                labels,
                prefix,
                n_cols=3,
            )
        )
        st.markdown("---")

    # 2. Plaque burden
    if grouped["AI-based quantitative plaque burden"]:
        st.markdown("### 2. AI-based quantitative plaque burden")
        data.update(
            render_feature_inputs(
                grouped["AI-based quantitative plaque burden"],
                defaults,
                numeric_features,
                categorical_choices,
                labels,
                prefix,
                n_cols=2,
            )
        )
        st.markdown("---")

    # 3. CT-MPI + CT-FFR
    if grouped["AI-based CT-MPI parameters and CT-FFR"]:
        st.markdown("### 3. AI-based CT-MPI parameters and CT-FFR")
        data.update(
            render_feature_inputs(
                grouped["AI-based CT-MPI parameters and CT-FFR"],
                defaults,
                numeric_features,
                categorical_choices,
                labels,
                prefix,
                n_cols=3,
            )
        )

    # 4. Other inputs (fallback)
    if grouped["Other inputs"]:
        st.markdown("---")
        st.markdown("### 4. Other inputs")
        data.update(
            render_feature_inputs(
                grouped["Other inputs"],
                defaults,
                numeric_features,
                categorical_choices,
                labels,
                prefix,
                n_cols=3,
            )
        )

    return pd.DataFrame([data], columns=features)


def render_output(model: Any, meta: Dict[str, Any], input_df: pd.DataFrame) -> None:
    probs = model.predict_proba(input_df)[0]
    classes = [int(c) for c in model.classes_]
    pred = int(model.predict(input_df)[0])

    chart_df = pd.DataFrame(
        {
            "Phenotype": [format_cluster_name(c) for c in classes],
            "Probability": probs,
            "ClusterID": classes,
        }
    )

    chart = (
        alt.Chart(chart_df)
        .mark_bar(size=70)
        .encode(
            x=alt.X(
                "Phenotype:N",
                sort=chart_df["Phenotype"].tolist(),
                axis=alt.Axis(labelAngle=0, labelLimit=500, title=None),
            ),
            y=alt.Y(
                "Probability:Q",
                scale=alt.Scale(domain=[0, 1]),
                axis=alt.Axis(title="Probability"),
            ),
            color=alt.Color(
                "ClusterID:N",
                scale=alt.Scale(
                    domain=[1, 2, 3],
                    range=["#E64B35", "#4DBBD5", "#00A087"],
                ),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("Phenotype:N"),
                alt.Tooltip("Probability:Q", format=".3f"),
            ],
        )
        .properties(height=380)
    )

    st.markdown("---")
    st.subheader("Phenotype assignment")
    left, right = st.columns([1, 2])

    with left:
        st.markdown(cluster_box_html(pred), unsafe_allow_html=True)
        st.markdown(get_risk_prompt(pred))

    with right:
        st.markdown("**Probability distribution**")
        st.altair_chart(chart, use_container_width=True)

    with st.expander("View raw probabilities"):
        for c, p in zip(classes, probs):
            st.write(f"**{format_cluster_name(c)}**: {100 * float(p):.1f}%")

    with st.expander("View model inputs used for this calculation"):
        st.dataframe(input_df.T.rename(columns={0: "Value"}), use_container_width=True)


def artifact_status() -> None:
    with st.expander("Artifact configuration"):
        st.write(f"**Model file:** `{MODEL_FILE}`")
        st.write(f"**Meta file:** `{META_FILE}`")
        st.write(f"Model file found: **{MODEL_FILE.exists()}**")
        st.write(f"Meta file found: **{META_FILE.exists()}**")


# -----------------------------------------------------------------------------
# UI
# -----------------------------------------------------------------------------
st.title("🫀 CAD Phenotype Calculator")
st.markdown(
    "This app implements the **final externally applicable phenotype projection model** "
    "from the current study and returns phenotype probabilities for the three prespecified CAD phenogroups."
)

st.markdown(
    "**Model type:** L2-penalized multinomial logistic regression classifier"
)
st.caption(
    "Research-use calculator for phenotype assignment and supportive risk stratification."
)

artifact_status()

if not MODEL_FILE.exists() or not META_FILE.exists():
    st.error(
        "Model artifacts were not found. Upload or place the final model and metadata files "
        "in the configured artifact path, or set CAD_MODEL_FILE and CAD_META_FILE as environment variables."
    )
    st.stop()

try:
    model, meta = load_model_and_meta(str(MODEL_FILE), str(META_FILE))
except Exception as exc:
    st.error(f"Failed to load model artifacts: {exc}")
    st.stop()

if "features" not in meta or not meta["features"]:
    st.error("The metadata file must contain a non-empty 'features' list.")
    st.stop()

with st.form("cad_phenotype_form"):
    input_df = build_input_df(meta, "final_model")
    submitted = st.form_submit_button("Calculate phenotype", type="primary")

if submitted:
    try:
        render_output(model, meta, input_df)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

st.markdown("---")
st.caption(
    "⚠️ Disclaimer: This tool is intended for research and supportive risk stratification only. "
    "It does not replace clinician judgment, formal guideline-based management, or independent image interpretation."
)