"""
Complete runtime Computer Vision pipeline.

The pipeline:

1. Captures multiple frames.
2. Analyses facial-expression probabilities.
3. Calculates the visual negative-affect score.
4. Returns the result directly in memory.

The CV result is not automatically saved here. It will later be included
inside the complete multimodal assessment record.
"""

from __future__ import annotations

from typing import Any, Dict

from computer_vision.capture import capture_frame_sequence
from computer_vision.emotion_detection import analyse_frame_sequence
from computer_vision.visual_negative_affect_score import (
    build_cv_fusion_output,
    print_visual_score_result,
)


def run_cv_pipeline(
    display_result: bool = True,
) -> Dict[str, Any]:
    """
    Run the complete Computer Vision assessment.

    Parameters
    ----------
    display_result:
        Whether to print the result in the terminal.

    Returns
    -------
    Dict[str, Any]
        Fusion-ready Computer Vision result.
    """

    try:
        frames = capture_frame_sequence()

        if not frames:
            result = {
                "cv_available": False,
                "cv_score": None,
                "dominant_emotion": None,
                "dominant_confidence": None,
                "valid_frame_ratio": 0.0,
                "frames_requested": 0,
                "frames_analysed": 0,
                "frames_rejected": 0,
                "reason": (
                    "No camera frames were captured. "
                    "The user may have cancelled the assessment."
                ),
            }

            if display_result:
                print_visual_score_result(result)

            return result

        emotion_analysis = analyse_frame_sequence(frames)

        cv_result = build_cv_fusion_output(
            emotion_analysis
        )

        # Keep the full emotion analysis temporarily in memory.
        # This can be included in the final complete assessment record.
        cv_result["emotion_analysis"] = emotion_analysis

        if display_result:
            print_visual_score_result(cv_result)

        return cv_result

    except Exception as error:
        result = {
            "cv_available": False,
            "cv_score": None,
            "dominant_emotion": None,
            "dominant_confidence": None,
            "valid_frame_ratio": 0.0,
            "frames_requested": 0,
            "frames_analysed": 0,
            "frames_rejected": 0,
            "reason": str(error),
        }

        if display_result:
            print("\nComputer Vision analysis failed.")
            print(f"Reason: {error}")

        return result


def test_cv_pipeline() -> None:
    """
    Run the Computer Vision pipeline independently.
    """

    print("\n" + "=" * 60)
    print("COMPUTER VISION RUNTIME PIPELINE")
    print("=" * 60)

    result = run_cv_pipeline(
        display_result=True
    )

    print("\nFusion-ready CV output")
    print("-" * 60)
    print(
        {
            "cv_available": result.get("cv_available"),
            "cv_score": result.get("cv_score"),
            "dominant_emotion": result.get(
                "dominant_emotion"
            ),
            "dominant_confidence": result.get(
                "dominant_confidence"
            ),
            "valid_frame_ratio": result.get(
                "valid_frame_ratio"
            ),
        }
    )


if __name__ == "__main__":
    test_cv_pipeline()