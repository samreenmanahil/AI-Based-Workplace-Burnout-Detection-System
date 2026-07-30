# Multimodal Employee Burnout Streamlit App

Files:
- `app.py`: integrated ML + NLP + CV + fusion interface
- `nlp_predict.py`: loads `models/nlp/nlp_model.joblib`
- `cv_predict.py`: adapts your existing `computer_vision.cv_pipeline.run_cv_pipeline`
- `fusion.py`: weighted multimodal fusion
- `save_assessment.py`: saves JSON assessment records
- `requirements.txt`

## Required project layout

```text
My MSc Project/
├── app.py
├── ml_predict.py
├── nlp_predict.py
├── cv_predict.py
├── fusion.py
├── save_assessment.py
├── computer_vision/
│   ├── __init__.py
│   └── cv_pipeline.py
├── models/
│   ├── feature_engineered/
│   │   ├── best_model.joblib
│   │   ├── onehot_encoder.joblib
│   │   └── ml_metadata.joblib
│   └── nlp/
│       ├── nlp_model.joblib
│       └── nlp_metadata.json   # optional
└── outputs/
```

## Important

The package does not generate dummy NLP or CV values.

- NLP only works after your trained NLP pipeline is exported to:
  `models/nlp/nlp_model.joblib`
- CV calls your existing:
  `computer_vision.cv_pipeline.run_cv_pipeline(...)`

The CV function must return either:
- a number between 0 and 1, or
- a dictionary containing one of:
  `cv_score`, `visual_stress_score`, `stress_score`,
  `burnout_score`, `probability`, or `score`.

## Run

```powershell
pip install -r requirements.txt
streamlit run app.py
```
