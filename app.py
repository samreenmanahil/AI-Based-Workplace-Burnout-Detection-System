from __future__ import annotations

from pathlib import Path
from typing import Any
import importlib
import sys

import pandas as pd
import streamlit as st
from joblib import load

# ==========================================================
# PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="Multimodal Employee Burnout Assessment",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ==========================================================
# PROJECT PATHS
# ==========================================================

CURRENT_DIR = Path(__file__).resolve().parent
ROOT_CANDIDATES = [
    CURRENT_DIR,
    CURRENT_DIR.parent,
    CURRENT_DIR.parent.parent,
]

PROJECT_ROOT = next(
    (folder for folder in ROOT_CANDIDATES if (folder / "models").exists()),
    CURRENT_DIR,
)

MODELS_DIR = PROJECT_ROOT / "models"

for folder in [
    CURRENT_DIR,
    PROJECT_ROOT,
    PROJECT_ROOT / "src",
    PROJECT_ROOT / "machine_learning",
    PROJECT_ROOT / "nlp",
    PROJECT_ROOT / "computer_vision",
]:
    if folder.exists() and str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

from nlp_predict import analyse_employee_feedback
from cv_predict import analyse_face_image
from fusion import fuse_burnout_scores
from save_assessment import save_complete_assessment

# ==========================================================
# ML IMPORT
# ==========================================================

try:
    ml_predict_module = importlib.import_module("ml_predict")
    predict_employee_burnout = ml_predict_module.predict_employee_burnout

    if hasattr(ml_predict_module, "PROJECT_ROOT"):
        ml_predict_module.PROJECT_ROOT = PROJECT_ROOT

    if hasattr(ml_predict_module, "MODELS_DIR"):
        ml_predict_module.MODELS_DIR = MODELS_DIR

except Exception as exc:
    st.error("Could not import ml_predict.py.")
    st.exception(exc)
    st.stop()

# ==========================================================
# SETTINGS
# ==========================================================

PIPELINE_LABELS = {
    "feature_engineered": "Feature-engineered pipeline",
    "baseline": "Baseline pipeline",
}

ENGINEERED_FEATURES = {
    "mental_health_index",
    "workload_index",
    "work_life_support_index",
    "lifestyle_index",
    "screen_workload_interaction",
}

FIELD_LABELS = {
    "age": "Age",
    "gender": "Gender",
    "job_role": "Job role",
    "experience_years": "Years of experience",
    "company_size": "Company size",
    "work_mode": "Work mode",
    "work_hours_per_week": "Work hours per week",
    "overtime_hours": "Overtime hours per week",
    "meetings_per_day": "Meetings per day",
    "deadlines_missed": "Deadlines missed",
    "job_satisfaction": "Job satisfaction",
    "manager_support": "Manager support",
    "work_life_balance": "Work-life balance",
    "sleep_hours": "Sleep hours per night",
    "physical_activity_days": "Physical activity days per week",
    "screen_time_hours": "Screen time per day",
    "caffeine_intake": "Daily caffeine intake",
    "social_support_score": "Social support score",
    "has_therapy": "Currently receiving therapy",
    "stress_level": "Stress level",
    "anxiety_score": "Anxiety score",
    "depression_score": "Depression score",
    "seeks_professional_help": "Seeks professional help",
}

HELP_TEXT = {
    "work_hours_per_week": "Enter the employee's usual weekly working hours.",
    "overtime_hours": "Enter additional hours worked beyond normal contracted hours.",
    "meetings_per_day": "Average number of meetings on a working day.",
    "deadlines_missed": "Use the same definition used in the training dataset.",
    "job_satisfaction": "Choose the level that best describes current job satisfaction.",
    "manager_support": "Choose how supported the employee feels by their manager.",
    "work_life_balance": "Choose the level that best describes work-life balance.",
    "stress_level": "Choose the employee's current level of work-related stress.",
    "anxiety_score": "Choose the level that best describes current anxiety symptoms.",
    "depression_score": "Choose the level that best describes current low-mood symptoms.",
}

# ==========================================================
# METADATA
# ==========================================================

@st.cache_resource
def load_metadata(pipeline_name: str) -> dict[str, Any]:
    metadata_path = MODELS_DIR / pipeline_name / "ml_metadata.joblib"

    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata not found: {metadata_path}")

    metadata = load(metadata_path)

    if not isinstance(metadata, dict):
        raise TypeError("The saved ML metadata must be a dictionary.")

    return metadata


def available_pipelines() -> list[str]:
    available: list[str] = []

    for pipeline_name in PIPELINE_LABELS:
        pipeline_dir = MODELS_DIR / pipeline_name

        required_files = [
            pipeline_dir / "best_model.joblib",
            pipeline_dir / "onehot_encoder.joblib",
            pipeline_dir / "ml_metadata.joblib",
        ]

        if all(path.exists() for path in required_files):
            available.append(pipeline_name)

    return available

# ==========================================================
# FORM HELPERS
# ==========================================================

def readable_label(column_name: str) -> str:
    return FIELD_LABELS.get(
        column_name,
        column_name.replace("_", " ").title(),
    )


def field_group(column_name: str) -> str:
    personal = {
        "age", "gender", "job_role", "experience_years",
        "company_size", "work_mode",
    }

    workload = {
        "work_hours_per_week", "overtime_hours", "meetings_per_day",
        "deadlines_missed", "screen_time_hours", "caffeine_intake",
    }

    wellbeing = {
        "job_satisfaction", "manager_support", "work_life_balance",
        "sleep_hours", "physical_activity_days", "social_support_score",
        "has_therapy", "stress_level", "anxiety_score",
        "depression_score", "seeks_professional_help",
    }

    if column_name in personal:
        return "Personal and employment information"

    if column_name in workload:
        return "Workload and working pattern"

    if column_name in wellbeing:
        return "Wellbeing and support"

    return "Additional information"


RATING_FIELDS = {
    "job_satisfaction", "manager_support", "work_life_balance",
    "social_support_score", "stress_level", "anxiety_score",
    "depression_score",
}

# The interface shows only clear verbal choices. Internally these are mapped
# to the original 0–10 scale expected by the trained model.
RATING_LEVEL_VALUES = {
    "Low": 2.0,
    "Moderate": 5.0,
    "High": 8.0,
}

BOOLEAN_FIELDS = {"has_therapy", "seeks_professional_help"}


def render_rating_widget(column_name: str) -> float:
    selected_label = st.selectbox(
        readable_label(column_name),
        options=list(RATING_LEVEL_VALUES.keys()),
        index=1,
        help=HELP_TEXT.get(column_name),
        key=f"field_{column_name}",
    )
    return float(RATING_LEVEL_VALUES[selected_label])


def render_boolean_widget(column_name: str) -> int:
    selected = st.selectbox(
        readable_label(column_name),
        options=["No", "Yes"],
        help=HELP_TEXT.get(column_name),
        key=f"field_{column_name}",
    )
    return 1 if selected == "Yes" else 0


def numeric_widget_settings(column_name: str) -> dict[str, Any]:
    settings: dict[str, dict[str, Any]] = {
        "age": {"min_value": 18, "max_value": 80, "value": 30, "step": 1},
        "experience_years": {
            "min_value": 0.0, "max_value": 60.0, "value": 5.0, "step": 0.5
        },
        "work_hours_per_week": {
            "min_value": 0.0, "max_value": 100.0, "value": 40.0, "step": 1.0
        },
        "overtime_hours": {
            "min_value": 0.0, "max_value": 60.0, "value": 5.0, "step": 1.0
        },
        "meetings_per_day": {
            "min_value": 0.0, "max_value": 20.0, "value": 3.0, "step": 1.0
        },
        "deadlines_missed": {
            "min_value": 0.0, "max_value": 50.0, "value": 0.0, "step": 1.0
        },
        "sleep_hours": {
            "min_value": 0.0, "max_value": 14.0, "value": 7.0, "step": 0.5
        },
        "physical_activity_days": {
            "min_value": 0.0, "max_value": 7.0, "value": 3.0, "step": 1.0
        },
        "screen_time_hours": {
            "min_value": 0.0, "max_value": 24.0, "value": 8.0, "step": 0.5
        },
        "caffeine_intake": {
            "min_value": 0.0, "max_value": 20.0, "value": 2.0, "step": 1.0
        },
    }

    if column_name in RATING_FIELDS:
        return {
            "min_value": 0.0,
            "max_value": 10.0,
            "value": 5.0,
            "step": 1.0,
        }

    return settings.get(
        column_name,
        {
            "min_value": 0.0,
            "max_value": 1000.0,
            "value": 0.0,
            "step": 1.0,
        },
    )


def render_categorical_widget(column_name: str, options: list[str]) -> str:
    clean_options = [str(option) for option in options]

    if not clean_options:
        return st.text_input(
            readable_label(column_name),
            help=HELP_TEXT.get(column_name),
            key=f"field_{column_name}",
        )

    return st.selectbox(
        readable_label(column_name),
        options=clean_options,
        help=HELP_TEXT.get(column_name),
        key=f"field_{column_name}",
    )


def render_numerical_widget(column_name: str) -> float | int:
    if column_name in RATING_FIELDS:
        return render_rating_widget(column_name)

    if column_name in BOOLEAN_FIELDS:
        return render_boolean_widget(column_name)

    settings = numeric_widget_settings(column_name)

    return st.number_input(
        readable_label(column_name),
        min_value=settings["min_value"],
        max_value=settings["max_value"],
        value=settings["value"],
        step=settings["step"],
        help=HELP_TEXT.get(column_name),
        key=f"field_{column_name}",
    )


def render_employee_form(metadata: dict[str, Any]) -> dict[str, Any]:
    original_columns = list(metadata.get("original_input_columns", []))
    categorical_columns = set(metadata.get("categorical_columns", []))
    categorical_values = metadata.get(
        "categorical_values_seen_during_training",
        {},
    )

    input_columns = [
        column
        for column in original_columns
        if column not in ENGINEERED_FEATURES
    ]

    groups = [
        "Personal and employment information",
        "Workload and working pattern",
        "Wellbeing and support",
        "Additional information",
    ]

    employee_data: dict[str, Any] = {}

    for group in groups:
        group_columns = [
            column for column in input_columns
            if field_group(column) == group
        ]

        if not group_columns:
            continue

        st.subheader(group)
        left, right = st.columns(2)

        for index, column_name in enumerate(group_columns):
            target_column = left if index % 2 == 0 else right

            with target_column:
                if column_name in categorical_columns:
                    employee_data[column_name] = render_categorical_widget(
                        column_name=column_name,
                        options=categorical_values.get(column_name, []),
                    )
                else:
                    employee_data[column_name] = render_numerical_widget(
                        column_name
                    )

        st.divider()

    return employee_data

# ==========================================================
# RESULT HELPERS
# ==========================================================

def risk_band(score: float) -> tuple[str, str]:
    if score < 0.35:
        return "Low", "The combined model indicates comparatively low burnout risk."

    if score < 0.65:
        return "Moderate", "The combined model indicates moderate burnout risk."

    return "High", "The combined model indicates comparatively high burnout risk."


def show_component_result(
    title: str,
    result: dict[str, Any],
    score_key: str,
) -> None:
    st.subheader(title)

    available = bool(result.get("available", result.get("ml_available", False)))

    if not available:
        st.warning(result.get("error", f"{title} was unavailable."))
        return

    score = float(result[score_key])
    st.metric(f"{title} score", f"{score * 100:.1f}%")

    details = {
        key: value
        for key, value in result.items()
        if key not in {score_key, "available", "ml_available"}
    }

    if details:
        with st.expander(f"{title} technical details"):
            st.json(details)


def display_final_result(
    ml_result: dict[str, Any],
    nlp_result: dict[str, Any],
    cv_result: dict[str, Any],
    fusion_result: dict[str, Any],
) -> None:
    st.header("Final multimodal assessment")

    score = float(fusion_result["fusion_score"])
    band, explanation = risk_band(score)

    metric_1, metric_2, metric_3 = st.columns(3)

    metric_1.metric("Final burnout-risk score", f"{score * 100:.1f}%")
    metric_2.metric("Risk band", band)
    metric_3.metric(
        "Final decision",
        "Elevated risk" if fusion_result["prediction"] == 1 else "Low risk",
    )

    st.progress(score)
    st.info(explanation)

    component_1, component_2, component_3 = st.columns(3)

    with component_1:
        show_component_result("ML", ml_result, "ml_score")

    with component_2:
        show_component_result("NLP", nlp_result, "nlp_score")

    with component_3:
        show_component_result("CV", cv_result, "cv_score")

    with st.expander("Fusion details"):
        st.json(fusion_result)

    st.warning(
        "This is an academic decision-support prototype, not a medical "
        "diagnosis. Do not use it as the only basis for health or employment "
        "decisions."
    )

# ==========================================================
# APPLICATION
# ==========================================================

def main() -> None:
    st.title("🧠 Multimodal Employee Burnout Assessment")

    st.write(
        "This application combines an ML questionnaire, written employee "
        "feedback analysed by NLP, and a face image analysed by computer vision."
    )

    pipelines = available_pipelines()

    if not pipelines:
        st.error("No complete archived ML pipeline was found.")
        st.code(
            "models/feature_engineered/best_model.joblib\n"
            "models/feature_engineered/onehot_encoder.joblib\n"
            "models/feature_engineered/ml_metadata.joblib"
        )
        st.stop()

    with st.sidebar:
        st.header("Assessment settings")

        selected_pipeline = st.selectbox(
            "ML pipeline",
            options=pipelines,
            format_func=lambda value: PIPELINE_LABELS[value],
        )

        ml_weight = st.slider("ML weight", 0.0, 1.0, 0.50, 0.05)
        nlp_weight = st.slider("NLP weight", 0.0, 1.0, 0.30, 0.05)
        cv_weight = st.slider("CV weight", 0.0, 1.0, 0.20, 0.05)

        st.caption(
            "Weights are automatically normalised. For final dissertation "
            "experiments, use fixed validated weights rather than changing them "
            "for individual assessments."
        )

        threshold = st.slider(
            "Final decision threshold",
            0.0,
            1.0,
            0.50,
            0.01,
        )

        st.divider()
        st.write(
            "**Privacy:** Do not enter names, email addresses, employee IDs, "
            "or other directly identifying information."
        )

    try:
        metadata = load_metadata(selected_pipeline)
    except Exception as exc:
        st.error("The selected ML metadata could not be loaded.")
        st.exception(exc)
        st.stop()

    tab_ml, tab_nlp, tab_cv = st.tabs(
        ["1. ML questionnaire", "2. NLP feedback", "3. CV face capture"]
    )

    with tab_ml:
        employee_data = render_employee_form(metadata)

    with tab_nlp:
        feedback_text = st.text_area(
            "Employee feedback",
            height=180,
            placeholder=(
                "Example: I feel exhausted after work and find it difficult "
                "to concentrate or recover before the next day."
            ),
        )

    with tab_cv:
        image_source = st.radio(
            "Image source",
            ["Use camera", "Upload image"],
            horizontal=True,
        )

        if image_source == "Use camera":
            face_image = st.camera_input("Capture a clear front-facing image")
        else:
            face_image = st.file_uploader(
                "Upload a face image",
                type=["jpg", "jpeg", "png"],
            )

        st.caption(
            "Use one clear, front-facing face. The CV score is an experimental "
            "visual-stress signal and must not be treated as a clinical result."
        )

    consent = st.checkbox(
        "I confirm this assessment is authorised and the participant has "
        "consented to the processing of questionnaire, text, and image data."
    )

    submitted = st.button(
        "Run complete multimodal assessment",
        type="primary",
        use_container_width=True,
    )

    if not submitted:
        return

    if not consent:
        st.warning("Please confirm consent before running the assessment.")
        return

    if not feedback_text.strip():
        st.warning("Please enter employee feedback for NLP analysis.")
        return

    if face_image is None:
        st.warning("Please capture or upload a face image for CV analysis.")
        return

    with st.spinner("Running ML, NLP, CV and fusion pipelines..."):
        ml_result = predict_employee_burnout(
            employee_data=employee_data,
            pipeline_name=selected_pipeline,
        )

        # Standardise ML availability key for the fusion module.
        ml_result["available"] = bool(ml_result.get("ml_available", False))

        nlp_result = analyse_employee_feedback(
            feedback_text=feedback_text,
            project_root=PROJECT_ROOT,
        )

        cv_result = analyse_face_image(
            uploaded_image=face_image,
            project_root=PROJECT_ROOT,
        )

        fusion_result = fuse_burnout_scores(
            ml_result=ml_result,
            nlp_result=nlp_result,
            cv_result=cv_result,
            weights={
                "ml": ml_weight,
                "nlp": nlp_weight,
                "cv": cv_weight,
            },
            threshold=threshold,
        )

        saved_path = save_complete_assessment(
            employee_data=employee_data,
            feedback_text=feedback_text,
            ml_result=ml_result,
            nlp_result=nlp_result,
            cv_result=cv_result,
            fusion_result=fusion_result,
            project_root=PROJECT_ROOT,
        )

    display_final_result(
        ml_result=ml_result,
        nlp_result=nlp_result,
        cv_result=cv_result,
        fusion_result=fusion_result,
    )

    st.success(f"Assessment record saved to: {saved_path}")


if __name__ == "__main__":
    main()