# ADPKD Prognosis — English interface

Live English app: https://adpkdprognosis-en.streamlit.app/

Run from this repository directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app_en.py
```

Open http://localhost:8501 in your browser.

The English interface provides individual and batch predictions, SHAP explanations,
three feature importance measures, a downloadable logistic regression formula and model details.
All interface labels, template headers and generated results are in English. Legacy model
feature keys remain unchanged internally, preserving preprocessing and prediction behavior.
The original Chinese application remains available through `streamlit run app.py`.

## Deployment

Push the repository changes, then create a Streamlit Community Cloud application using
this repository, your release branch and entry point `app_en.py`. Choose an available
English application subdomain. The English application is deployed at https://adpkdprognosis-en.streamlit.app/ (Python 3.13).
Keep `app.py`, `models/`, `data/` and the dependency files alongside the English entry point.

See [the deployment explanation](docs/远程访问与英文版部署讲解.md) for the architecture,
publication instructions, institutional hosting and corrections to the older deployment notes.

## Inputs

Download the English Excel template from the batch prediction tab. Use numeric inputs;
binary history fields use 0/1. Blank values use training medians. Age at hypertension
onset uses the original sentinel 99 when there is no hypertension history. Legacy
headers are also accepted; supplying both English and legacy columns for one feature
is rejected. Downloaded results include only model features and predictions.

## Model and data handling

The existing serialized XGBoost model is reused without retraining. The logistic model
is a separate reference model, not an exact replacement for XGBoost. Reported performance
is inherited from the project, not independently revalidated here.

Inputs and uploaded files are processed on the hosting server. This interface does not
write patient tables to disk; closing the browser is not an immediate deletion guarantee.
Use synthetic or appropriately de-identified data for public demonstrations.
