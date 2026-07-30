"""
Runtime application for the multimodal burnout assessment.

This file will later connect:

1. Machine Learning prediction
2. NLP prediction
3. Computer Vision prediction
4. Fusion model
5. Complete assessment saving
"""

from computer_vision.cv_pipeline import run_cv_pipeline


def run_assessment() -> None:
    """
    Run one complete burnout assessment.

    At this stage, only the Computer Vision module is connected.
    ML, NLP and fusion will be connected after their prediction
    functions are ready.
    """

    print("\n" + "=" * 70)
    print("MULTIMODAL BURNOUT ASSESSMENT")
    print("=" * 70)

    print("\nStep 1: Running Computer Vision module...")

    cv_result = run_cv_pipeline(
        display_result=True
    )

    print("\n" + "-" * 70)
    print("CV RESULT RETURNED TO APPLICATION")
    print("-" * 70)

    print(
        f"CV available: "
        f"{cv_result.get('cv_available')}"
    )

    print(
        f"Visual negative-affect score: "
        f"{cv_result.get('cv_score')}"
    )

    print(
        f"Dominant emotion: "
        f"{cv_result.get('dominant_emotion')}"
    )

    print(
        f"Frames analysed: "
        f"{cv_result.get('frames_analysed')}"
    )

    print(
        f"Valid-frame ratio: "
        f"{cv_result.get('valid_frame_ratio')}"
    )

    print("\nAssessment test completed.")

    print(
        "\nNote: ML, NLP, fusion and complete-result saving "
        "will be connected in the next stages."
    )


if __name__ == "__main__":
    run_assessment()