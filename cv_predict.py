from __future__ import annotations

from pathlib import Path
from typing import Any
import importlib
import inspect
import tempfile

import numpy as np
from PIL import Image


def _normalise_existing_result(result: Any) -> dict[str, Any]:
    """
    Convert different existing CV-pipeline outputs into one standard format.
    """

    if isinstance(result, (int, float, np.floating)):
        score = float(result)
        return {
            "available": True,
            "cv_score": max(0.0, min(1.0, score)),
            "prediction": int(score >= 0.50),
        }

    if not isinstance(result, dict):
        raise TypeError("The CV pipeline must return a dictionary or number.")

    score_keys = [
        "cv_score",
        "visual_stress_score",
        "stress_score",
        "burnout_score",
        "probability",
        "score",
    ]

    score = None

    for key in score_keys:
        if key in result:
            score = float(result[key])
            break

    if score is None:
        raise KeyError(
            "CV result does not contain a recognised score key. "
            f"Expected one of: {score_keys}"
        )

    # Convert percentage-like values to 0-1.
    if score > 1.0 and score <= 100.0:
        score /= 100.0

    score = max(0.0, min(1.0, score))

    normalised = dict(result)
    normalised.update(
        {
            "available": True,
            "cv_score": score,
            "prediction": int(score >= 0.50),
        }
    )

    return normalised


def _save_uploaded_image(uploaded_image: Any) -> Path:
    """
    Save a Streamlit UploadedFile/CameraInput to a temporary image file.
    """

    image = Image.open(uploaded_image).convert("RGB")

    temp_file = tempfile.NamedTemporaryFile(
        suffix=".jpg",
        delete=False,
    )
    temp_path = Path(temp_file.name)
    temp_file.close()

    image.save(temp_path, format="JPEG", quality=95)
    return temp_path


def _call_existing_cv_pipeline(image_path: Path) -> Any:
    """
    Call the user's existing computer_vision.cv_pipeline.run_cv_pipeline.

    The adapter supports common parameter names:
    image_path, file_path, path, image, frame.
    """

    module = importlib.import_module("computer_vision.cv_pipeline")
    function = getattr(module, "run_cv_pipeline")
    signature = inspect.signature(function)
    parameter_names = list(signature.parameters)

    if not parameter_names:
        return function()

    image = Image.open(image_path).convert("RGB")
    frame = np.asarray(image)

    kwargs: dict[str, Any] = {}

    for name in parameter_names:
        lowered = name.lower()

        if lowered in {"image_path", "file_path", "path"}:
            kwargs[name] = str(image_path)
        elif lowered in {"image", "pil_image"}:
            kwargs[name] = image
        elif lowered in {"frame", "image_array", "array"}:
            kwargs[name] = frame

    if kwargs:
        return function(**kwargs)

    # Last-resort positional call.
    return function(str(image_path))


def analyse_face_image(
    uploaded_image: Any,
    project_root: str | Path,
) -> dict[str, Any]:
    """
    Analyse a captured/uploaded face using the existing CV pipeline.

    Required existing function:
        computer_vision/cv_pipeline.py
        def run_cv_pipeline(...)

    This file is an adapter; it does not invent a dummy CV score.
    """

    if uploaded_image is None:
        return {
            "available": False,
            "error": "No face image was supplied.",
        }

    temp_path: Path | None = None

    try:
        temp_path = _save_uploaded_image(uploaded_image)
        raw_result = _call_existing_cv_pipeline(temp_path)
        result = _normalise_existing_result(raw_result)
        result["temporary_image_path"] = str(temp_path)
        return result

    except ModuleNotFoundError:
        return {
            "available": False,
            "error": (
                "computer_vision.cv_pipeline could not be imported. "
                "Keep your computer_vision folder in the project root and "
                "ensure cv_pipeline.py contains run_cv_pipeline()."
            ),
        }

    except Exception as exc:
        return {
            "available": False,
            "error": f"CV analysis failed: {exc}",
        }

    finally:
        # The temporary image is removed after processing.
        if temp_path is not None and temp_path.exists():
            try:
                temp_path.unlink()
            except OSError:
                pass