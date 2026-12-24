from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

# -----------------------------------------------------------------------------
# APP CONFIGURATION
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Fitness Log Progress Coach",
    page_icon="💪",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
PROMPTS_DIR = BASE_DIR / "prompts"
SAMPLE_CSV = DATA_DIR / "workout_log.csv"

REQUIRED_COLUMNS = [
    "date",
    "exercise",
    "sets",
    "reps",
    "weight_kg",
    "duration_min",
    "effort",
]
NUMERIC_COLUMNS = ["sets", "reps", "weight_kg", "duration_min", "effort"]
DAYS_OF_WEEK = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

# Current Gemini model name. It can be changed here if model access changes.
GEMINI_MODEL = "gemini-helium"

# The 10% limit is evaluated against resistance rep-volume because the required
# JSON plan schema only contains day, exercise, sets and reps. Cardio minutes
# and weighted tonnage are shown separately and are not combined with reps.

DEFAULT_SUMMARY_PROMPT = """You are a supportive, responsible fitness training-log coach.
Write a motivating weekly progress summary using ONLY the supplied Python-calculated metrics.
Celebrate measurable improvements without inventing progress. Mention consistency and effort
where relevant. If a previous-week comparison is missing, say that there is not enough history
for a comparison. Keep the response clear, encouraging, practical, and under 160 words.
Do not provide medical, injury, diagnosis, treatment, or supplement advice. Do not recommend
aggressive increases. Do not claim that a particular workout is safe for a specific person.
"""

DEFAULT_PLAN_PROMPT = """You are a conservative fitness workout-planning assistant.
Create a simple next-week RESISTANCE-EXERCISE plan using only the exercise names supplied.
The plan must use the supplied days and have integer sets and reps. Use manageable values.
The total planned rep-volume is the sum of sets multiplied by reps for every plan item.
The Python application independently checks the 10% limit, so do not try to exceed the
provided maximum. Aim below the maximum rather than trying to use every available rep.
Do not include cardio exercises because the required plan format has no cardio-duration field.
Do not give medical, injury, diagnosis, treatment, or supplement advice. Do not invent
personal health information or make claims about what is safe for a particular person.
"""

PLAN_JSON_SCHEMA = {
    "type": "object",
    "properties": {
        "plan": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "day": {"type": "string", "enum": DAYS_OF_WEEK},
                    "exercise": {"type": "string"},
                    "sets": {"type": "integer", "minimum": 1, "maximum": 5},
                    "reps": {"type": "integer", "minimum": 1, "maximum": 30},
                },
                "required": ["day", "exercise", "sets", "reps"],
            },
        }
    },
    "required": ["plan"],
}


# -----------------------------------------------------------------------------
# PAGE STYLING
# -----------------------------------------------------------------------------
st.markdown(
    """
    <style>
        :root {
            color-scheme: dark;
            --bg: #080d09;
            --surface: #101811;
            --surface-2: #141f17;
            --line: #263629;
            --text: #f1f7f0;
            --muted: #a2b2a4;
            --lime: #c4f36a;
            --lime-strong: #a8df45;
        }

        html, body, [data-testid="stAppViewContainer"] {
            background: radial-gradient(circle at 78% 0%, #17271a 0%, var(--bg) 38%);
            color: var(--text);
        }
        [data-testid="stHeader"] {
            background: rgba(8, 13, 9, .78);
        }
        [data-testid="stToolbar"] { right: 1rem; }
        .block-container {
            max-width: 1480px;
            padding-top: 1.8rem;
            padding-bottom: 3rem;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #101a12 0%, #0b120d 100%);
            border-right: 1px solid #263629;
        }
        [data-testid="stSidebar"] > div:first-child { padding-top: 1.4rem; }
        [data-testid="stSidebar"] * { color: #e7f0e5; }
        [data-testid="stSidebar"] hr { border-color: #2a3a2d; }

        h1, h2, h3, h4, h5, h6 {
            color: var(--text) !important;
            letter-spacing: -0.025em;
        }
        p, li, label, .stMarkdown { color: #d0dbd0; }
        [data-testid="stCaptionContainer"] p,
        .small-note { color: var(--muted) !important; }

        .hero {
            position: relative;
            overflow: hidden;
            padding: 1.8rem 2rem;
            border-radius: 24px;
            border: 1px solid #344a35;
            background:
                radial-gradient(circle at 88% 20%, rgba(196,243,106,.17), transparent 28%),
                linear-gradient(120deg, #17271a 0%, #132018 56%, #101811 100%);
            box-shadow: 0 18px 50px rgba(0,0,0,.22);
            margin: 0 0 1.5rem 0;
        }
        .hero:after {
            content: "";
            position: absolute;
            width: 230px;
            height: 230px;
            right: 5%;
            top: -115px;
            border: 1px solid rgba(196,243,106,.20);
            border-radius: 50%;
            box-shadow: 0 0 0 24px rgba(196,243,106,.035), 0 0 0 50px rgba(196,243,106,.025);
            pointer-events: none;
        }
        .hero-kicker {
            display: inline-flex;
            align-items: center;
            gap: .5rem;
            color: var(--lime) !important;
            font-size: .72rem;
            font-weight: 800;
            letter-spacing: .16em;
            text-transform: uppercase;
            margin-bottom: .65rem;
        }
        .hero-kicker span {
            width: 7px; height: 7px; border-radius: 50%;
            background: var(--lime); display: inline-block;
            box-shadow: 0 0 12px rgba(196,243,106,.75);
        }
        .hero h1 {
            color: #f7fbf5 !important;
            margin: 0;
            font-size: clamp(2rem, 4vw, 3rem);
            line-height: 1.08;
            font-weight: 850;
        }
        .hero h1 span { color: var(--lime); }
        .hero p {
            color: #bdcbbb !important;
            margin: .75rem 0 0 0;
            max-width: 760px;
            font-size: 1rem;
            line-height: 1.6;
        }
        .hero-tags { display: flex; gap: .55rem; flex-wrap: wrap; margin-top: 1.15rem; }
        .hero-tag {
            color: #dce9d8;
            background: rgba(255,255,255,.055);
            border: 1px solid rgba(215,235,210,.13);
            border-radius: 999px;
            padding: .36rem .7rem;
            font-size: .72rem;
            font-weight: 650;
        }
        .sidebar-brand {
            display: flex; align-items: center; gap: .75rem;
            padding: .35rem 0 1rem 0;
        }
        .brand-mark {
            width: 42px; height: 42px; border-radius: 13px;
            display: grid; place-items: center;
            color: #11190d; background: var(--lime);
            font-size: 1.05rem; font-weight: 950;
            box-shadow: 0 6px 22px rgba(196,243,106,.17);
        }
        .brand-name { color: #f4f8f1; font-weight: 850; font-size: 1rem; line-height: 1.1; }
        .brand-sub { color: #91a392; font-size: .68rem; margin-top: .22rem; letter-spacing: .09em; text-transform: uppercase; }
        .section-kicker {
            color: var(--lime) !important;
            font-size: .68rem; font-weight: 800;
            letter-spacing: .15em; text-transform: uppercase;
            margin: .2rem 0 .35rem 0;
        }
        .section-note { color: var(--muted) !important; font-size: .9rem; margin-top: -.35rem; }

        div[data-testid="stMetric"] {
            background: linear-gradient(145deg, #152119 0%, #101811 100%);
            border: 1px solid #2b3d2e;
            padding: 1rem 1.1rem;
            border-radius: 18px;
            min-height: 118px;
            box-shadow: 0 8px 22px rgba(0,0,0,.12);
        }
        div[data-testid="stMetric"] label,
        div[data-testid="stMetricLabel"] p {
            color: #9daf9e !important;
            font-size: .78rem !important;
            font-weight: 650 !important;
        }
        div[data-testid="stMetricValue"] {
            color: #f4f9f1 !important;
            font-weight: 850 !important;
        }
        div[data-testid="stMetricDelta"] { font-size: .76rem !important; }

        .stButton > button, .stDownloadButton > button {
            border-radius: 12px;
            border: 1px solid #3b543a;
            background: #1b2a1d;
            color: #eff7eb;
            font-weight: 750;
            padding: .58rem 1rem;
            transition: all .18s ease;
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            border-color: var(--lime);
            color: var(--lime);
            background: #243624;
            transform: translateY(-1px);
        }
        .stButton > button[kind="primary"] {
            background: var(--lime) !important;
            border-color: var(--lime) !important;
            color: #14200f !important;
        }
        .stButton > button[kind="primary"]:hover {
            background: var(--lime-strong) !important;
            border-color: var(--lime-strong) !important;
            color: #14200f !important;
        }

        div[data-baseweb="select"] > div,
        div[data-testid="stTextInput"] input,
        div[data-testid="stTextArea"] textarea {
            background: #111b14 !important;
            color: #eef5eb !important;
            border-color: #344936 !important;
            border-radius: 11px !important;
        }
        div[data-testid="stFileUploader"] section {
            background: #111b14;
            border: 1px dashed #526d4b;
            border-radius: 15px;
        }
        div[data-testid="stFileUploader"] section * { color: #dce8d8 !important; }
        [data-testid="stDataFrame"], [data-testid="stTable"] {
            border: 1px solid #2b3d2e;
            border-radius: 14px;
            overflow: hidden;
        }
        [data-testid="stExpander"] {
            background: rgba(17,27,20,.72);
            border: 1px solid #2b3d2e;
            border-radius: 14px;
        }
        [data-testid="stAlert"] { border-radius: 13px; }
        hr { border-color: #293a2c; }
        a { color: var(--lime) !important; }
        @media (max-width: 700px) {
            .block-container { padding-left: 1rem; padding-right: 1rem; }
            .hero { padding: 1.35rem; border-radius: 18px; }
            .hero:after { right: -100px; }
        }
    </style>
    """,
    unsafe_allow_html=True,
)


# -----------------------------------------------------------------------------
# PROMPT FILES
# -----------------------------------------------------------------------------
def ensure_prompt_files() -> None:
    """Create the assignment's prompt files when they do not already exist."""
    PROMPTS_DIR.mkdir(parents=True, exist_ok=True)
    prompt_files = {
        "progress_summary.txt": DEFAULT_SUMMARY_PROMPT,
        "weekly_plan.txt": DEFAULT_PLAN_PROMPT,
    }
    for filename, content in prompt_files.items():
        path = PROMPTS_DIR / filename
        if not path.exists() or not path.read_text(encoding="utf-8").strip():
            path.write_text(content.strip() + "\n", encoding="utf-8")


def read_prompt(filename: str, fallback: str) -> str:
    path = PROMPTS_DIR / filename
    try:
        value = path.read_text(encoding="utf-8").strip()
        return value if value else fallback.strip()
    except OSError:
        return fallback.strip()


ensure_prompt_files()


# -----------------------------------------------------------------------------
# DATA LOADING AND VALIDATION
# -----------------------------------------------------------------------------
def validate_workout_data(raw_df: pd.DataFrame) -> pd.DataFrame:
    """Validate a workout CSV and return a clean DataFrame with derived columns."""
    if raw_df is None or raw_df.empty:
        raise ValueError("The CSV file is empty. Please upload a CSV containing workout rows.")

    df = raw_df.copy()
    df.columns = [str(column).strip().lower() for column in df.columns]

    duplicated_columns = pd.Index(df.columns)[pd.Index(df.columns).duplicated()].tolist()
    if duplicated_columns:
        raise ValueError(
            "Duplicate column names were found after normalizing column names: "
            + ", ".join(sorted(set(duplicated_columns)))
        )

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(
            "The CSV is missing required columns: " + ", ".join(missing_columns)
        )

    # Keep only the columns required by the assignment. Extra columns are ignored.
    df = df[REQUIRED_COLUMNS].copy()

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    bad_dates = df["date"].isna()
    if bad_dates.any():
        rows = (df.index[bad_dates] + 2).tolist()[:8]
        raise ValueError(
            "Some dates are blank or invalid. Check CSV row(s): "
            + ", ".join(map(str, rows))
        )

    df["exercise"] = df["exercise"].astype("string").str.strip()
    bad_exercises = df["exercise"].isna() | df["exercise"].eq("")
    if bad_exercises.any():
        rows = (df.index[bad_exercises] + 2).tolist()[:8]
        raise ValueError(
            "Exercise names cannot be blank. Check CSV row(s): "
            + ", ".join(map(str, rows))
        )

    for column in NUMERIC_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")
        bad_values = df[column].isna()
        if bad_values.any():
            rows = (df.index[bad_values] + 2).tolist()[:8]
            raise ValueError(
                f"Column '{column}' contains blank or non-numeric values in CSV row(s): "
                + ", ".join(map(str, rows))
            )

    for column in NUMERIC_COLUMNS:
        if not np.isfinite(df[column].to_numpy(dtype=float)).all():
            raise ValueError(f"Column '{column}' contains an infinite or non-finite value.")

    for column in ["sets", "reps"]:
        non_integer = ~np.isclose(df[column] % 1, 0)
        if non_integer.any():
            rows = (df.index[non_integer] + 2).tolist()[:8]
            raise ValueError(
                f"Column '{column}' must contain whole numbers. Check CSV row(s): "
                + ", ".join(map(str, rows))
            )

    df["sets"] = df["sets"].astype(int)
    df["reps"] = df["reps"].astype(int)

    if (df["sets"] < 1).any():
        raise ValueError("Every workout row must have at least 1 set.")
    if (df["reps"] < 0).any():
        raise ValueError("Reps cannot be negative.")
    if (df["weight_kg"] < 0).any():
        raise ValueError("Weight cannot be negative. Use 0 for bodyweight exercises.")
    if (df["duration_min"] < 0).any():
        raise ValueError("Duration cannot be negative.")
    if not df["effort"].between(1, 10).all():
        raise ValueError("Effort must be between 1 and 10.")

    # Each row must describe either resistance work (reps > 0) or cardio
    # (reps == 0 and duration > 0), not both at the same time.
    invalid_activity = ((df["reps"] == 0) & (df["duration_min"] <= 0)) | (
        (df["reps"] > 0) & (df["duration_min"] > 0)
    )
    if invalid_activity.any():
        rows = (df.index[invalid_activity] + 2).tolist()[:8]
        raise ValueError(
            "Each row needs reps greater than 0 or cardio duration greater than 0. "
            "Check CSV row(s): " + ", ".join(map(str, rows))
        )

    df["exercise"] = df["exercise"].astype(str)
    df["rep_volume"] = df["sets"] * df["reps"]
    df["weighted_volume_kg"] = df["rep_volume"] * df["weight_kg"]
    df["week_start"] = df["date"].dt.to_period("W-SUN").dt.start_time
    df["workout_type"] = np.where(df["duration_min"] > 0, "Cardio", "Resistance")

    return df.sort_values(["date", "exercise"]).reset_index(drop=True)


def load_csv_source(uploaded_file: Any) -> tuple[pd.DataFrame, str]:
    """Read the uploaded CSV, or the sample CSV when no upload is selected."""
    if uploaded_file is not None:
        try:
            return pd.read_csv(uploaded_file), f"Uploaded file: {uploaded_file.name}"
        except pd.errors.EmptyDataError as exc:
            raise ValueError("The uploaded CSV has no data or column headers.") from exc
        except Exception as exc:
            raise ValueError(f"Could not read the uploaded CSV: {exc}") from exc

    if SAMPLE_CSV.exists():
        try:
            return pd.read_csv(SAMPLE_CSV), f"Sample file: {SAMPLE_CSV.relative_to(BASE_DIR)}"
        except pd.errors.EmptyDataError as exc:
            raise ValueError("data/workout_log.csv is empty. Generate or replace the sample CSV.") from exc
        except Exception as exc:
            raise ValueError(f"Could not read data/workout_log.csv: {exc}") from exc

    raise ValueError(
        "No CSV was uploaded and data/workout_log.csv was not found. "
        "Run 'python generate.py' or upload a workout CSV."
    )


# -----------------------------------------------------------------------------
# PANDAS METRICS
# -----------------------------------------------------------------------------
def calculate_weekly_metrics(df: pd.DataFrame) -> pd.DataFrame:
    weekly = (
        df.groupby("week_start", as_index=False)
        .agg(
            rep_volume=("rep_volume", "sum"),
            weighted_volume_kg=("weighted_volume_kg", "sum"),
            cardio_minutes=("duration_min", "sum"),
            workout_days=("date", lambda values: values.dt.date.nunique()),
            exercise_rows=("exercise", "count"),
            average_effort=("effort", "mean"),
        )
        .sort_values("week_start")
        .reset_index(drop=True)
    )
    return weekly


def calculate_personal_bests(df: pd.DataFrame) -> pd.DataFrame:
    """Create per-exercise personal bests using pandas aggregations."""
    results: list[dict[str, Any]] = []

    for exercise, group in df.groupby("exercise"):
        resistance = group[group["reps"] > 0].copy()
        cardio = group[group["duration_min"] > 0].copy()

        best_weight: float | None = None
        best_session_reps: int | None = None
        best_cardio_minutes: float | None = None

        if not resistance.empty:
            weighted_rows = resistance[resistance["weight_kg"] > 0]
            if not weighted_rows.empty:
                best_weight = float(weighted_rows["weight_kg"].max())

            per_day_reps = resistance.groupby(resistance["date"].dt.date)["rep_volume"].sum()
            if not per_day_reps.empty:
                best_session_reps = int(per_day_reps.max())

        if not cardio.empty:
            per_day_minutes = cardio.groupby(cardio["date"].dt.date)["duration_min"].sum()
            if not per_day_minutes.empty:
                best_cardio_minutes = float(per_day_minutes.max())

        results.append(
            {
                "Exercise": exercise,
                "Best weight (kg)": best_weight,
                "Best session reps": best_session_reps,
                "Best cardio session (min)": best_cardio_minutes,
            }
        )

    best_df = pd.DataFrame(results)
    if not best_df.empty:
        best_df = best_df.sort_values("Exercise").reset_index(drop=True)
    return best_df


def get_week_row(weekly: pd.DataFrame, week_start: pd.Timestamp) -> dict[str, Any] | None:
    match = weekly[weekly["week_start"] == week_start]
    if match.empty:
        return None
    return match.iloc[0].to_dict()


def prepare_ai_context(
    df: pd.DataFrame,
    weekly: pd.DataFrame,
    bests: pd.DataFrame,
    selected_week: pd.Timestamp,
) -> dict[str, Any]:
    """Build a small, relevant context object; never send the complete CSV to Gemini."""
    this_week = df[df["week_start"] == selected_week].copy()
    previous_week_start = selected_week - pd.Timedelta(days=7)
    current_metrics = get_week_row(weekly, selected_week)
    previous_metrics = get_week_row(weekly, previous_week_start)

    exercise_metrics = (
        this_week.groupby("exercise", as_index=False)
        .agg(
            rep_volume=("rep_volume", "sum"),
            cardio_minutes=("duration_min", "sum"),
            average_effort=("effort", "mean"),
        )
        .sort_values("rep_volume", ascending=False)
        .head(10)
    )

    # Limit examples to 12 rows and only the assignment's workout columns.
    recent_rows = (
        this_week.sort_values("date")[REQUIRED_COLUMNS]
        .tail(12)
        .copy()
    )
    recent_rows["date"] = recent_rows["date"].dt.strftime("%Y-%m-%d")

    return make_json_safe({
        "selected_week_start": selected_week.strftime("%Y-%m-%d"),
        "selected_week_end": (selected_week + pd.Timedelta(days=6)).strftime("%Y-%m-%d"),
        "current_week_metrics": current_metrics,
        "previous_week_metrics": previous_metrics,
        "exercise_metrics_for_selected_week": exercise_metrics.to_dict(orient="records"),
        "personal_bests": bests.head(15).to_dict(orient="records"),
        "recent_workout_rows_max_12": recent_rows.to_dict(orient="records"),
        "volume_definition": (
            "Resistance rep-volume = sum of sets multiplied by reps. "
            "Cardio minutes and weighted tonnage are separate metrics."
        ),
    })


def make_json_safe(value: Any) -> Any:
    """Convert pandas/NumPy values and missing numbers into valid JSON values."""
    if isinstance(value, dict):
        return {str(key): make_json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [make_json_safe(item) for item in value]
    if value is None:
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if pd.isna(value):
        return None
    return value


# -----------------------------------------------------------------------------
# GEMINI API
# -----------------------------------------------------------------------------
def get_gemini_api_key() -> str | None:
    """Read the key from Streamlit secrets first, then from .env/environment."""
    load_dotenv(BASE_DIR / ".env")

    secret_key = None
    try:
        secret_key = st.secrets.get("GEMINI_API_KEY", None)
    except Exception:
        secret_key = None

    key = secret_key or os.getenv("GEMINI_API_KEY")
    if isinstance(key, str):
        key = key.strip()
    return key or None


def create_gemini_client(api_key: str):
    try:
        from google import genai
    except ImportError as exc:
        raise RuntimeError(
            "The Gemini SDK is not installed. Update requirements.txt to use "
            "'google-genai', then run: pip install -r requirements.txt"
        ) from exc

    return genai.Client(api_key=api_key)


def generate_ai_summary(api_key: str, context: dict[str, Any]) -> str:
    from google.genai import types

    prompt_instructions = read_prompt("progress_summary.txt", DEFAULT_SUMMARY_PROMPT)
    prompt = (
        prompt_instructions
        + "\n\nUse the following compact JSON context. These metrics were calculated in Python.\n"
        + json.dumps(make_json_safe(context), ensure_ascii=False, default=str, allow_nan=False)
    )

    client = create_gemini_client(api_key)
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.35,
                max_output_tokens=700,
            ),
        )
        text = getattr(response, "text", None)
        if not text or not str(text).strip():
            raise ValueError("Gemini returned an empty summary. Please try again.")
        return str(text).strip()
    finally:
        try:
            client.close()
        except Exception:
            pass


def generate_ai_plan(
    api_key: str,
    selected_week: pd.Timestamp,
    baseline_volume: int,
    allowed_exercises: list[str],
    weekly_days: int,
) -> dict[str, Any]:
    from google.genai import types

    maximum_volume = int(np.floor(baseline_volume * 1.10 + 1e-9))
    prompt_instructions = read_prompt("weekly_plan.txt", DEFAULT_PLAN_PROMPT)

    plan_context = {
        "baseline_week_start": selected_week.strftime("%Y-%m-%d"),
        "baseline_resistance_rep_volume": int(baseline_volume),
        "maximum_allowed_planned_rep_volume": int(maximum_volume),
        "volume_formula": "sum of sets multiplied by reps for every plan item",
        "allowed_exercises_from_uploaded_log": allowed_exercises[:20],
        "days_trained_in_baseline_week": int(weekly_days),
        "planning_rules": [
            "Use only the supplied exercise names.",
            "Use 2 to 5 training days and leave rest days between demanding sessions when practical.",
            "Use 1 to 5 sets and 1 to 30 reps per plan item.",
            "The total of sets times reps across all plan items must be no more than the maximum allowed value.",
            "Return only the plan object matching the requested JSON schema.",
        ],
    }

    prompt = (
        prompt_instructions
        + "\n\nCreate the next week's plan from this compact context:\n"
        + json.dumps(plan_context, ensure_ascii=False)
    )

    client = create_gemini_client(api_key)
    try:
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.2,
                max_output_tokens=1400,
                response_mime_type="application/json",
                response_json_schema=PLAN_JSON_SCHEMA,
            ),
        )

        response_text = getattr(response, "text", None)
        if not response_text or not str(response_text).strip():
            parsed = getattr(response, "parsed", None)
            if isinstance(parsed, dict):
                payload = parsed
            else:
                raise ValueError("Gemini returned an empty or unreadable plan.")
        else:
            try:
                payload = json.loads(str(response_text))
            except json.JSONDecodeError as exc:
                raise ValueError("Gemini returned invalid JSON. Please generate the plan again.") from exc

        return validate_ai_plan(payload, baseline_volume, allowed_exercises)
    finally:
        try:
            client.close()
        except Exception:
            pass


# -----------------------------------------------------------------------------
# PYTHON-ENFORCED AI PLAN VALIDATION
# -----------------------------------------------------------------------------
def validate_ai_plan(
    payload: Any,
    baseline_volume: int,
    allowed_exercises: list[str],
) -> dict[str, Any]:
    """Validate structure and reject any AI plan that breaks the 10% cap."""
    if not isinstance(payload, dict) or not isinstance(payload.get("plan"), list):
        raise ValueError("The AI response does not match the required JSON structure.")

    plan_items = payload["plan"]
    if not plan_items:
        raise ValueError("The AI returned an empty plan. Please try generating it again.")
    if len(plan_items) > 20:
        raise ValueError("The AI returned too many plan rows. The plan was rejected.")

    allowed_lookup = {name.casefold(): name for name in allowed_exercises}
    cleaned_items: list[dict[str, Any]] = []
    seen_day_exercises: set[tuple[str, str]] = set()

    for index, item in enumerate(plan_items, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Plan item {index} is not a JSON object.")

        required_keys = {"day", "exercise", "sets", "reps"}
        if not required_keys.issubset(item.keys()):
            raise ValueError(f"Plan item {index} is missing one or more required fields.")

        day = str(item["day"]).strip().title()
        if day not in DAYS_OF_WEEK:
            raise ValueError(f"Plan item {index} contains an invalid day: {day}.")

        exercise_raw = str(item["exercise"]).strip()
        exercise = allowed_lookup.get(exercise_raw.casefold())
        if not exercise:
            raise ValueError(
                f"The AI suggested '{exercise_raw}', which is not in the uploaded workout log. "
                "The plan was rejected."
            )

        sets_value = item["sets"]
        reps_value = item["reps"]
        if isinstance(sets_value, bool) or not isinstance(sets_value, int):
            raise ValueError(f"Plan item {index}: sets must be a whole number.")
        if isinstance(reps_value, bool) or not isinstance(reps_value, int):
            raise ValueError(f"Plan item {index}: reps must be a whole number.")
        if not 1 <= sets_value <= 5:
            raise ValueError(f"Plan item {index}: sets must be between 1 and 5.")
        if not 1 <= reps_value <= 30:
            raise ValueError(f"Plan item {index}: reps must be between 1 and 30.")

        key = (day, exercise.casefold())
        if key in seen_day_exercises:
            raise ValueError(f"The AI repeated {exercise} on {day}. The plan was rejected.")
        seen_day_exercises.add(key)

        cleaned_items.append(
            {"day": day, "exercise": exercise, "sets": sets_value, "reps": reps_value}
        )

    planned_volume = sum(item["sets"] * item["reps"] for item in cleaned_items)
    maximum_allowed = int(np.floor(baseline_volume * 1.10 + 1e-9))

    if planned_volume > maximum_allowed:
        raise ValueError(
            "AI plan rejected by Python: planned rep-volume is "
            f"{planned_volume}, but the maximum allowed is {maximum_allowed} "
            f"(baseline {baseline_volume} + 10%). Generate a new plan."
        )

    return {
        "plan": cleaned_items,
        "baseline_volume": int(baseline_volume),
        "planned_volume": int(planned_volume),
        "maximum_allowed_volume": int(maximum_allowed),
        "increase_percent": round(
            ((planned_volume - baseline_volume) / baseline_volume) * 100, 2
        ) if baseline_volume else 0.0,
    }


# -----------------------------------------------------------------------------
# DASHBOARD DISPLAY HELPERS
# -----------------------------------------------------------------------------
def week_label(week_start: pd.Timestamp) -> str:
    week_end = week_start + pd.Timedelta(days=6)
    return f"{week_start:%d %b %Y} – {week_end:%d %b %Y}"


def display_personal_bests(bests: pd.DataFrame) -> None:
    if bests.empty:
        st.info("No personal-best values are available yet.")
        return

    display_df = bests.copy()
    display_df["Best weight (kg)"] = display_df["Best weight (kg)"].apply(
        lambda value: "—" if pd.isna(value) else f"{value:g} kg"
    )
    display_df["Best session reps"] = display_df["Best session reps"].apply(
        lambda value: "—" if pd.isna(value) else f"{int(value)} reps"
    )
    display_df["Best cardio session (min)"] = display_df["Best cardio session (min)"].apply(
        lambda value: "—" if pd.isna(value) else f"{value:g} min"
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)


def show_ai_error(error: Exception) -> None:
    st.error(f"Gemini could not complete this request: {error}")
    st.caption(
        "Check that GEMINI_API_KEY is present in .streamlit/secrets.toml, "
        "that google-genai is installed, and that your Google AI Studio project "
        "has access to the selected model. Do not paste your API key into the app or chat."
    )


# -----------------------------------------------------------------------------
# MAIN USER INTERFACE
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker"><span></span> YOUR PERSONAL TRAINING ANALYTICS</div>
        <h1>Fitness Log <span>Progress Coach</span></h1>
        <p>Turn your workout history into clear progress insights. Track consistency,
        celebrate personal bests, and build a measured next-week plan with Google Gemini.</p>
        <div class="hero-tags">
            <span class="hero-tag">PANDAS ANALYTICS</span>
            <span class="hero-tag">GEMINI AI COACH</span>
            <span class="hero-tag">10% PLAN SAFETY CHECK</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <div class="brand-mark">FC</div>
            <div>
                <div class="brand-name">Fitness Coach</div>
                <div class="brand-sub">Progress dashboard</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.header("Upload & Controls")
    uploaded_file = st.file_uploader(
        "Upload your workout CSV",
        type=["csv"],
        help="Required columns: date, exercise, sets, reps, weight_kg, duration_min, effort.",
    )
    st.divider()
    st.markdown("**Dataset requirements**")
    st.caption("Minimum recommended size: 80 rows. Synthetic sample data is available in data/workout_log.csv.")
    st.markdown("**AI model**")
    st.caption(GEMINI_MODEL)
    st.divider()
    st.caption("Do not upload real personal or confidential information.")

try:
    raw_data, data_source = load_csv_source(uploaded_file)
    workout_df = validate_workout_data(raw_data)
except ValueError as error:
    st.error(str(error))
    st.stop()
except Exception as error:
    st.error(f"Unexpected data-loading error: {error}")
    st.stop()

if len(workout_df) < 80:
    st.warning(
        f"This dataset contains {len(workout_df)} rows. The assignment recommends at least 80 rows. "
        "You can still use the app for testing."
    )
else:
    st.success(f"Dataset loaded successfully: {len(workout_df)} workout rows.")

st.markdown(
    f"<div class='section-kicker'>YOUR TRAINING OVERVIEW</div>"
    f"<div class='section-note'><b>Data source:</b> {data_source} &nbsp; · &nbsp; "
    f"<b>Date range:</b> {workout_df['date'].min():%d %b %Y} to "
    f"{workout_df['date'].max():%d %b %Y}</div>",
    unsafe_allow_html=True,
)

# Dataset preview
with st.expander("📄 Preview uploaded workout data", expanded=False):
    st.dataframe(workout_df[REQUIRED_COLUMNS], use_container_width=True, hide_index=True)

weekly_metrics = calculate_weekly_metrics(workout_df)
personal_bests = calculate_personal_bests(workout_df)

# Choose which uploaded week will be used as the baseline for the next-week plan.
week_options = weekly_metrics["week_start"].sort_values().tolist()
latest_week = week_options[-1]
selected_week = st.selectbox(
    "Select the workout week to analyze and use as the plan baseline",
    options=week_options,
    index=len(week_options) - 1,
    format_func=week_label,
)
selected_week_df = workout_df[workout_df["week_start"] == selected_week].copy()
selected_week_metrics = get_week_row(weekly_metrics, selected_week)
previous_week_start = selected_week - pd.Timedelta(days=7)
previous_week_metrics = get_week_row(weekly_metrics, previous_week_start)

st.subheader("📊 Weekly progress overview")
metric_cols = st.columns(4)
metric_cols[0].metric("Workout days", int(selected_week_metrics["workout_days"]))
metric_cols[1].metric("Resistance rep-volume", f"{int(selected_week_metrics['rep_volume']):,}")
metric_cols[2].metric("Weighted volume", f"{selected_week_metrics['weighted_volume_kg']:,.0f} kg-reps")
metric_cols[3].metric("Cardio time", f"{selected_week_metrics['cardio_minutes']:,.0f} min")

st.caption(
    "Rep-volume = sets × reps for resistance exercises. Weighted volume = sets × reps × kg. "
    "Cardio is tracked in minutes separately. The 10% plan rule uses rep-volume because "
    "the required plan JSON has no weight or cardio-duration fields."
)

# Weekly metrics chart
weekly_chart = weekly_metrics.copy()
weekly_chart["week_label"] = weekly_chart["week_start"].dt.strftime("%d %b %Y")
fig_weekly = px.line(
    weekly_chart,
    x="week_label",
    y="rep_volume",
    markers=True,
    title="Weekly resistance rep-volume",
    labels={"week_label": "Week starting", "rep_volume": "Total reps (sets × reps)"},
)
fig_weekly.update_traces(
    line=dict(color="#C4F36A", width=3),
    marker=dict(size=9, color="#D9FF91", line=dict(color="#101811", width=2)),
    fill="tozeroy",
    fillcolor="rgba(196,243,106,0.08)",
)
fig_weekly.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#101811",
    font=dict(color="#DCE8D8", family="Arial"),
    title_font=dict(color="#F1F7F0", size=17),
    margin=dict(l=10, r=10, t=55, b=10),
    hovermode="x unified",
    xaxis=dict(showgrid=False, zeroline=False),
    yaxis=dict(gridcolor="#293A2C", zeroline=False),
)
st.plotly_chart(fig_weekly, use_container_width=True)

# Detailed weekly metrics
with st.expander("View all weekly calculations", expanded=False):
    weekly_display = weekly_metrics.copy()
    weekly_display["week"] = weekly_display["week_start"].apply(week_label)
    weekly_display = weekly_display[
        [
            "week",
            "rep_volume",
            "weighted_volume_kg",
            "cardio_minutes",
            "workout_days",
            "exercise_rows",
            "average_effort",
        ]
    ].rename(
        columns={
            "week": "Week",
            "rep_volume": "Resistance rep-volume",
            "weighted_volume_kg": "Weighted volume (kg-reps)",
            "cardio_minutes": "Cardio minutes",
            "workout_days": "Days trained",
            "exercise_rows": "Workout rows",
            "average_effort": "Average effort",
        }
    )
    st.dataframe(weekly_display, use_container_width=True, hide_index=True)

# Exercise-by-exercise chart
st.subheader("🏋️ Progress by exercise")
exercise_names = sorted(workout_df["exercise"].unique().tolist())
selected_exercise = st.selectbox("Choose an exercise", exercise_names)
exercise_df = workout_df[workout_df["exercise"] == selected_exercise].copy()
exercise_weekly = (
    exercise_df.groupby("week_start", as_index=False)
    .agg(rep_volume=("rep_volume", "sum"), cardio_minutes=("duration_min", "sum"))
    .sort_values("week_start")
)
exercise_weekly["week_label"] = exercise_weekly["week_start"].dt.strftime("%d %b %Y")

if exercise_df["reps"].sum() > 0:
    exercise_fig = px.line(
        exercise_weekly,
        x="week_label",
        y="rep_volume",
        markers=True,
        title=f"{selected_exercise}: weekly rep-volume",
        labels={"week_label": "Week starting", "rep_volume": "Total reps (sets × reps)"},
    )
else:
    exercise_fig = px.line(
        exercise_weekly,
        x="week_label",
        y="cardio_minutes",
        markers=True,
        title=f"{selected_exercise}: weekly cardio duration",
        labels={"week_label": "Week starting", "cardio_minutes": "Minutes"},
    )
exercise_fig.update_traces(
    line=dict(color="#C4F36A", width=3),
    marker=dict(size=9, color="#D9FF91", line=dict(color="#101811", width=2)),
)
exercise_fig.update_layout(
    template="plotly_dark",
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="#101811",
    font=dict(color="#DCE8D8", family="Arial"),
    title_font=dict(color="#F1F7F0", size=17),
    margin=dict(l=10, r=10, t=55, b=10),
    xaxis=dict(showgrid=False, zeroline=False),
    yaxis=dict(gridcolor="#293A2C", zeroline=False),
)
st.plotly_chart(exercise_fig, use_container_width=True)

# Personal bests
st.subheader("🏆 Personal bests")
display_personal_bests(personal_bests)

# Consistency and comparisons
st.subheader("📅 Consistency and week-to-week comparison")
if previous_week_metrics is None:
    st.info("There is no workout history in the immediately previous calendar week, so a week-to-week comparison is not available.")
else:
    previous_volume = int(previous_week_metrics["rep_volume"])
    current_volume = int(selected_week_metrics["rep_volume"])
    previous_days = int(previous_week_metrics["workout_days"])
    current_days = int(selected_week_metrics["workout_days"])

    comparison_cols = st.columns(3)
    if previous_volume == 0:
        volume_change_text = "No prior resistance volume"
    else:
        volume_change = ((current_volume - previous_volume) / previous_volume) * 100
        volume_change_text = f"{volume_change:+.1f}%"
    comparison_cols[0].metric("Rep-volume change", volume_change_text)
    comparison_cols[1].metric("Days trained", f"{current_days} vs {previous_days}")
    comparison_cols[2].metric(
        "Average effort",
        f"{selected_week_metrics['average_effort']:.1f}/10",
    )

# -----------------------------------------------------------------------------
# RESPONSIBLE AI / PAIN-RELATED REMINDER
# -----------------------------------------------------------------------------
st.subheader("🛡️ Responsible fitness check-in")
user_check_in = st.text_area(
    "Optional check-in (not sent to Gemini)",
    placeholder="Example: I felt energetic this week. Do not enter personal or confidential details.",
    help="This text stays in this app session and is checked locally only. It is not included in the Gemini prompt.",
)
pain_terms = [
    "pain",
    "painful",
    "ache",
    "aching",
    "injury",
    "injured",
    "swelling",
    "hurt",
    "hurts",
    "discomfort",
]
if any(re.search(rf"\b{re.escape(term)}\b", user_check_in.lower()) for term in pain_terms):
    st.warning(
        "You mentioned pain or discomfort. This app cannot assess symptoms or provide medical advice. "
        "Please consult a qualified healthcare professional before continuing activities that concern you."
    )

st.info(
    "This application provides general workout-log tracking and educational feedback only. "
    "It does not provide medical, injury, diagnosis, treatment, or supplement advice. "
    "Consult a qualified professional for pain-related concerns."
)

# -----------------------------------------------------------------------------
# GEMINI AI FEATURES
# -----------------------------------------------------------------------------
st.markdown(
    "<div class='section-kicker'>YOUR AI TRAINING PARTNER</div>",
    unsafe_allow_html=True,
)
st.subheader("✨ Gemini AI Coach")
st.caption("Your workout statistics are calculated in Python. Gemini turns those verified metrics into an encouraging summary and draft plan.")
api_key = get_gemini_api_key()
if not api_key:
    st.warning(
        "Gemini API key not found. Add GEMINI_API_KEY to .streamlit/secrets.toml "
        "or to a local .env file, then restart Streamlit."
    )
else:
    st.caption(f"Gemini connection is configured. Model: {GEMINI_MODEL}")

ai_context = prepare_ai_context(workout_df, weekly_metrics, personal_bests, selected_week)

# Summary generation
if st.button("Generate weekly AI progress summary", type="primary", use_container_width=False):
    if not api_key:
        st.error("Add your Gemini API key before generating an AI summary.")
    else:
        try:
            with st.spinner("Gemini is reviewing your weekly metrics..."):
                summary_text = generate_ai_summary(api_key, ai_context)
            st.session_state["fitness_ai_summary"] = {
                "week": selected_week.strftime("%Y-%m-%d"),
                "text": summary_text,
            }
        except Exception as error:
            st.session_state["fitness_ai_summary_error"] = str(error)
            show_ai_error(error)

saved_summary = st.session_state.get("fitness_ai_summary")
if saved_summary and saved_summary.get("week") == selected_week.strftime("%Y-%m-%d"):
    st.markdown("#### Your weekly progress summary")
    st.write(saved_summary["text"])

# Next-week plan generation
baseline_volume = int(selected_week_metrics["rep_volume"])
maximum_allowed_volume = int(np.floor(baseline_volume * 1.10 + 1e-9))
allowed_resistance_exercises = sorted(
    selected_week_df.loc[selected_week_df["reps"] > 0, "exercise"].unique().tolist()
)

st.markdown("#### Next week's workout plan")
st.write(
    f"Baseline week: **{week_label(selected_week)}**  ·  "
    f"Last week's rep-volume: **{baseline_volume:,}**  ·  "
    f"Maximum allowed planned rep-volume (+10%): **{maximum_allowed_volume:,}**"
)

if baseline_volume == 0:
    st.warning(
        "A positive resistance plan cannot be generated because the selected baseline week has "
        "zero resistance rep-volume. A positive plan would break the 10% rule (10% of zero is zero). "
        "Select a week with resistance training or add a completed resistance workout to the log."
    )
elif not allowed_resistance_exercises:
    st.warning("No resistance exercises were found in the selected week. A resistance plan cannot be generated from this baseline.")
else:
    if st.button("Generate next week's plan with Gemini", use_container_width=False):
        if not api_key:
            st.error("Add your Gemini API key before generating the workout plan.")
        else:
            try:
                with st.spinner("Gemini is creating a plan; Python will verify the 10% rule..."):
                    plan_result = generate_ai_plan(
                        api_key=api_key,
                        selected_week=selected_week,
                        baseline_volume=baseline_volume,
                        allowed_exercises=allowed_resistance_exercises,
                        weekly_days=int(selected_week_metrics["workout_days"]),
                    )
                st.session_state["fitness_ai_plan"] = {
                    "week": selected_week.strftime("%Y-%m-%d"),
                    "result": plan_result,
                }
                st.session_state.pop("fitness_ai_plan_error", None)
            except Exception as error:
                st.session_state["fitness_ai_plan_error"] = str(error)
                st.session_state.pop("fitness_ai_plan", None)
                show_ai_error(error)

saved_plan = st.session_state.get("fitness_ai_plan")
if saved_plan and saved_plan.get("week") == selected_week.strftime("%Y-%m-%d"):
    plan_result = saved_plan["result"]
    plan_df = pd.DataFrame(plan_result["plan"])
    st.success(
        "Python validation passed: planned rep-volume is "
        f"{plan_result['planned_volume']:,}, within the maximum of "
        f"{plan_result['maximum_allowed_volume']:,}."
    )
    st.dataframe(plan_df, use_container_width=True, hide_index=True)
    with st.expander("View validated plan JSON", expanded=False):
        st.json({"plan": plan_result["plan"]})

    st.write(
        f"**Planned rep-volume:** {plan_result['planned_volume']:,} / "
        f"{plan_result['maximum_allowed_volume']:,} maximum"
    )
    st.download_button(
        label="Download next week's plan as JSON",
        data=json.dumps({"plan": plan_result["plan"]}, indent=2),
        file_name="next_week_workout_plan.json",
        mime="application/json",
    )

# -----------------------------------------------------------------------------
# FOOTER
# -----------------------------------------------------------------------------
st.divider()
st.caption(
    "Fitness Log Progress Coach · AI-33 · Python + Pandas + NumPy + Streamlit + Google Gemini. "
    "All data calculations and the 10% plan-volume validation are performed in Python."
)
