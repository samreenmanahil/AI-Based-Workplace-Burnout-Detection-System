"""
Multi-frame webcam capture for the Computer Vision module.

This file:
1. Opens the webcam
2. Gives the employee a preparation countdown
3. Captures several frames over a fixed duration
4. Keeps the frames temporarily in memory
5. Does not save facial images
"""

import time
from typing import List

import cv2
import numpy as np

from computer_vision.config import (
    CAMERA_INDEX,
    CAMERA_WINDOW_NAME,
    CAPTURE_DURATION_SECONDS,
    FRAME_CAPTURE_INTERVAL,
    FRAME_HEIGHT,
    FRAME_WIDTH,
    PREPARATION_SECONDS,
    QUIT_KEY,
    TARGET_FRAME_COUNT,
)


def open_camera() -> cv2.VideoCapture:
    """
    Open the webcam and apply the configured resolution.

    Returns
    -------
    cv2.VideoCapture
        Open webcam object.

    Raises
    ------
    RuntimeError
        If the webcam cannot be opened.
    """

    camera = cv2.VideoCapture(CAMERA_INDEX)

    if not camera.isOpened():
        raise RuntimeError(
            "Unable to open the webcam. "
            "Check camera permissions and make sure another "
            "application is not using the camera."
        )

    camera.set(
        cv2.CAP_PROP_FRAME_WIDTH,
        FRAME_WIDTH,
    )

    camera.set(
        cv2.CAP_PROP_FRAME_HEIGHT,
        FRAME_HEIGHT,
    )

    return camera


def add_instruction_text(
    frame: np.ndarray,
    first_line: str,
    second_line: str = "",
) -> np.ndarray:
    """
    Add instructions to a copy of the webcam frame.

    Parameters
    ----------
    frame:
        Original webcam frame.

    first_line:
        Main message displayed on the frame.

    second_line:
        Optional second message.

    Returns
    -------
    numpy.ndarray
        Display frame containing the instructions.
    """

    display_frame = frame.copy()

    cv2.putText(
        display_frame,
        first_line,
        (20, 35),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.75,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    if second_line:

        cv2.putText(
            display_frame,
            second_line,
            (20, 70),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    return display_frame


def capture_frame_sequence() -> List[np.ndarray]:
    """
    Capture several webcam frames over a fixed duration.

    The employee receives a preparation countdown before
    the actual frame capture begins.

    Frames are returned in memory and are not saved to disk.

    Press Q at any time to cancel the capture.

    Returns
    -------
    list[numpy.ndarray]
        List of captured webcam frames.
    """

    camera = open_camera()

    captured_frames: List[np.ndarray] = []

    print("Camera opened successfully.")
    print("Please look directly towards the camera.")
    print("Keep your face clearly visible.")
    print("Press Q to cancel.")

    try:

        # ==================================================
        # PREPARATION COUNTDOWN
        # ==================================================

        preparation_start = time.monotonic()

        while True:

            success, frame = camera.read()

            if not success or frame is None:
                raise RuntimeError(
                    "The webcam opened, but a frame "
                    "could not be read."
                )

            elapsed_time = (
                time.monotonic() - preparation_start
            )

            remaining_seconds = max(
                0,
                PREPARATION_SECONDS - int(elapsed_time),
            )

            display_frame = add_instruction_text(
                frame=frame,
                first_line=(
                    f"Facial analysis starts in: "
                    f"{remaining_seconds}"
                ),
                second_line=(
                    "Face the camera clearly. "
                    "Press Q to cancel."
                ),
            )

            cv2.imshow(
                CAMERA_WINDOW_NAME,
                display_frame,
            )

            pressed_key = cv2.waitKey(1) & 0xFF

            if pressed_key == QUIT_KEY:

                print("Facial analysis cancelled.")

                return []

            if elapsed_time >= PREPARATION_SECONDS:

                break

        # ==================================================
        # MULTI-FRAME CAPTURE
        # ==================================================

        capture_start = time.monotonic()

        next_capture_time = capture_start

        while len(captured_frames) < TARGET_FRAME_COUNT:

            success, frame = camera.read()

            if not success or frame is None:
                raise RuntimeError(
                    "A webcam frame could not be read "
                    "during facial capture."
                )

            current_time = time.monotonic()

            elapsed_capture_time = (
                current_time - capture_start
            )

            remaining_capture_time = max(
                0.0,
                CAPTURE_DURATION_SECONDS
                - elapsed_capture_time,
            )

            display_frame = add_instruction_text(
                frame=frame,
                first_line=(
                    "Capturing facial data: "
                    f"{len(captured_frames)}"
                    f"/{TARGET_FRAME_COUNT}"
                ),
                second_line=(
                    f"Time remaining: "
                    f"{remaining_capture_time:.1f} seconds. "
                    "Press Q to cancel."
                ),
            )

            cv2.imshow(
                CAMERA_WINDOW_NAME,
                display_frame,
            )

            pressed_key = cv2.waitKey(1) & 0xFF

            if pressed_key == QUIT_KEY:

                print("Facial analysis cancelled.")

                return []

            # Capture a frame only when the configured
            # interval has passed.
            if current_time >= next_capture_time:

                captured_frames.append(
                    frame.copy()
                )

                next_capture_time += (
                    FRAME_CAPTURE_INTERVAL
                )

            if (
                elapsed_capture_time
                >= CAPTURE_DURATION_SECONDS
            ):
                break

        print(
            f"Captured {len(captured_frames)} "
            "frames for analysis."
        )

        return captured_frames

    finally:

        camera.release()

        cv2.destroyAllWindows()


def test_camera_sequence() -> None:
    """
    Test the multi-frame webcam capture without running DeepFace.
    """

    try:

        frames = capture_frame_sequence()

        if not frames:

            print("No frames were captured.")

            return

        first_frame = frames[0]

        frame_height, frame_width = (
            first_frame.shape[:2]
        )

        print("\nCamera capture test completed.")
        print(
            f"Frames captured: {len(frames)}"
        )
        print(
            f"Frame width: {frame_width}"
        )
        print(
            f"Frame height: {frame_height}"
        )
        print(
            "Frames were kept temporarily in memory."
        )
        print(
            "No employee facial images were saved."
        )

    except Exception as error:

        print(
            f"Camera capture test failed: {error}"
        )


if __name__ == "__main__":

    test_camera_sequence()