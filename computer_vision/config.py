"""
Configuration file for the Computer Vision module.

This module performs:
1. Multi-frame webcam capture
2. DeepFace facial emotion recognition
3. Visual Negative Affect Indicator calculation
4. Fusion-ready output for ML + NLP
"""

from pathlib import Path

# ==========================================================
# PROJECT DIRECTORIES
# ==========================================================

CV_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CV_DIR.parent

OUTPUTS_DIR = PROJECT_ROOT / "outputs"
CV_OUTPUT_DIR = OUTPUTS_DIR / "computer_vision"

OUTPUTS_DIR.mkdir(exist_ok=True)
CV_OUTPUT_DIR.mkdir(exist_ok=True)


# ==========================================================
# CAMERA SETTINGS
# ==========================================================

CAMERA_INDEX = 0

FRAME_WIDTH = 640
FRAME_HEIGHT = 480

CAMERA_WINDOW_NAME = "Employee Facial Emotion Analysis"

QUIT_KEY = ord("q")

# ----------------------------------------------------------
# Multi-frame Capture Settings
# ----------------------------------------------------------

# Countdown before analysis starts
PREPARATION_SECONDS = 3

# Capture duration
CAPTURE_DURATION_SECONDS = 5

# Total frames to analyse
TARGET_FRAME_COUNT = 15

# Capture interval
FRAME_CAPTURE_INTERVAL = (
    CAPTURE_DURATION_SECONDS / TARGET_FRAME_COUNT
)

# Minimum valid analysed frames
MIN_VALID_FRAMES = 8

# Minimum valid frame ratio
MIN_VALID_FRAME_RATIO = 0.50


# ==========================================================
# DEEPFACE SETTINGS
# ==========================================================

DEEPFACE_ACTIONS = ["emotion"]

DETECTOR_BACKEND = "opencv"

ENFORCE_DETECTION = True

ALIGN_FACE = True

SUPPORTED_EMOTIONS = [

    "angry",

    "disgust",

    "fear",

    "happy",

    "sad",

    "surprise",

    "neutral",
]


# ==========================================================
# VISUAL NEGATIVE AFFECT INDICATOR
# ==========================================================

"""
These weights are NOT medical weights.

They are research heuristic weights designed for the
Computer Vision module only.

The final burnout prediction will be obtained after
fusion with ML and NLP.
"""

NEGATIVE_AFFECT_WEIGHTS = {

    "sad": 0.35,

    "fear": 0.25,

    "angry": 0.20,

    "disgust": 0.10,

    "neutral": 0.10,

}

# Happy emotion reduces the score
HAPPINESS_REDUCTION_WEIGHT = 0.25


# ==========================================================
# VISUAL INDICATOR THRESHOLDS
# ==========================================================

LOW_INDICATOR_THRESHOLD = 0.25

MODERATE_INDICATOR_THRESHOLD = 0.50

# Anything above MODERATE_INDICATOR_THRESHOLD
# will be considered Elevated.


# ==========================================================
# OUTPUT SETTINGS
# ==========================================================

SAVE_CAPTURED_IMAGES = False

SAVE_JSON_RESULTS = True


# ==========================================================
# PRIVACY MESSAGE
# ==========================================================

PRIVACY_MESSAGE = (
    "Employee facial images are processed only during "
    "runtime. Images are not permanently stored. "
    "Only numerical emotion probabilities and the "
    "visual indicator are saved."
)
# ==========================================================
# RESULT-SAVING SETTINGS
# ==========================================================

# Individual CV result files are not needed during normal runtime.
SAVE_INDIVIDUAL_CV_RESULTS = False

# Save one complete assessment containing ML, NLP, CV and fusion results.
SAVE_COMPLETE_ASSESSMENTS = True

# For privacy, captured face images should not be stored.
SAVE_CAPTURED_IMAGES = False


# ==========================================================
# DISCLAIMER
# ==========================================================

DISCLAIMER = (
    "This module performs facial emotion recognition "
    "using a pretrained DeepFace model. "
    "It provides only a Visual Negative Affect Indicator "
    "and does not independently diagnose burnout, "
    "stress, fatigue, anxiety or depression."
)