# Biomass-to-Hydrogen XGBoost Optimisation Platform

This is a clean Streamlit Community Cloud deployment package. It uses compact
XGBoost surrogate models to search the fixed, database-supported operating
domain for the feasible condition with the lowest predicted LCOH.

## Included runtime files

- `streamlit_app.py`: web interface and application entry point.
- `biomass_h2_optimizer.py`: constrained optimisation logic.
- `model4_excel03_deployment_xgb/`: six XGBoost prediction models.
- `model2_excel03_h2_comparison/operation_tuples.csv`: 4,471 allowed operating conditions.
- `requirements.txt`: pinned Python dependencies.

## Deploy to Streamlit Community Cloud

1. Extract this archive and run `replace_github_repository.ps1` in the extracted
   folder. It asks for explicit confirmation, then replaces the visible contents
   of the existing `master` branch. Do not delete the GitHub repository itself,
   as that can break the existing Streamlit Cloud connection.
2. In Streamlit Community Cloud, open the existing app settings, select the
   `master` branch and set the main file to `streamlit_app.py`.
3. Select Python 3.10 in Advanced settings, then reboot or redeploy the app.

## Run locally

```powershell
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

The model provides optimisation recommendations only within the 4,471
database-supported operating conditions. Confirm final design points with the
process simulator before using them as engineering design values.
