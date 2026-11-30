"""Streamlit deployment entry point for biomass-to-hydrogen optimisation.

Run locally with: streamlit run streamlit_app.py
The compact XGBoost model directory and operation_tuples.csv must remain beside
this file as described in STREAMLIT_DEPLOYMENT.md.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from biomass_h2_optimizer import BIOMASS_FEATURES, OPERATING_FEATURES, BiomassH2Optimiser


ROOT = Path(__file__).resolve().parent
EXAMPLE = {"C": 48.5, "H": 5.8, "O": 42.9, "N": 0.4, "S": 0.1,
           "ASH": 2.3, "VM": 72.0, "FC": 25.7, "LHV": 18.5}


@st.cache_resource(show_spinner="Loading compact XGBoost predictors once…")
def get_engine() -> BiomassH2Optimiser:
    """Keep the predictors and the biomass-result cache alive between reruns."""
    return BiomassH2Optimiser(ROOT)


def csv_bytes(frame: pd.DataFrame) -> bytes:
    return frame.to_csv(index=False).encode("utf-8-sig")


def operating_condition_table(row: pd.Series) -> pd.DataFrame:
    """Format one database-supported operation tuple for display."""
    columns = ["Drying", "G_agent_V", "G_temp", "water_V", "CaO_V", "Sorp_temp"]
    labels = {
        "Drying": "Drying (-)", "G_agent_V": "G_agent_V (kg/h)", "G_temp": "G_temp (°C)",
        "water_V": "water_V (kg/h)", "CaO_V": "CaO_V (kg/h)", "Sorp_temp": "Sorp_temp (°C)",
    }
    return pd.DataFrame([row[columns].rename(labels)])


def show_result(result) -> None:
    if result.status != "feasible":
        st.error(result.message)
        if not result.diagnostics.empty:
            d = result.diagnostics.iloc[0]
            st.warning(
                f"Separate predicted extrema across the 4,471 tested operation tuples: maximum H₂ purity = "
                f"{d['maximum_achievable_H2_purity_mol_percent']:.3f} mol%; maximum H₂ production = "
                f"{d['maximum_achievable_H2_production_kg_h']:.3f} kg/h. These values may occur at different "
                f"operating conditions and do not constitute a jointly feasible solution."
            )
            candidates = result.all_candidates
            purity_limit = candidates.loc[candidates["H2_purity_mol_percent"].idxmax()]
            production_limit = candidates.loc[candidates["H2"].idxmax()]
            st.subheader("Operation conditions yielding the separate predicted extrema")
            left, right = st.columns(2)
            with left:
                st.markdown(
                    f"**Maximum H₂ purity: {purity_limit['H2_purity_mol_percent']:.3f} mol%**  \n"
                    f"Predicted H₂ production: {purity_limit['H2']:.3f} kg/h; "
                    f"LCOH: {purity_limit['LCOH_USD_per_kg_H2']:.3f} USD/kg H₂"
                )
                st.dataframe(operating_condition_table(purity_limit).round(3), use_container_width=True, hide_index=True)
            with right:
                st.markdown(
                    f"**Maximum H₂ production: {production_limit['H2']:.3f} kg/h**  \n"
                    f"Predicted H₂ purity: {production_limit['H2_purity_mol_percent']:.3f} mol%; "
                    f"LCOH: {production_limit['LCOH_USD_per_kg_H2']:.3f} USD/kg H₂"
                )
                st.dataframe(operating_condition_table(production_limit).round(3), use_container_width=True, hide_index=True)
        return

    st.success(result.message)
    optimal = result.optimal.iloc[0]
    a, b, c = st.columns(3)
    a.metric("Predicted LCOH", f"{optimal['LCOH_USD_per_kg_H2']:.3f} USD/kg H₂")
    b.metric("Predicted H₂ production", f"{optimal['H2']:.3f} kg/h")
    c.metric("Predicted H₂ purity", f"{optimal['H2_purity_mol_percent']:.3f} mol%")

    st.subheader("XGBoost-predicted gas products")
    gases = result.optimal[["Captured C", "CO", "CO2", "CH4", "H2"]].rename(columns={
        "Captured C": "Captured C (kg/h)", "CO": "CO (kg/h)", "CO2": "CO2 (kg/h)",
        "CH4": "CH4 (kg/h)", "H2": "H2 (kg/h)"})
    st.dataframe(gases.round(3), use_container_width=True, hide_index=True)

    st.subheader("Selected database-supported operating condition")
    st.dataframe(operating_condition_table(optimal).round(3), use_container_width=True, hide_index=True)

    st.subheader("Download results")
    d1, d2, d3 = st.columns(3)
    d1.download_button("Optimal solution CSV", csv_bytes(result.optimal), "optimal_solution.csv", "text/csv")
    d2.download_button("Near-optimal solutions CSV", csv_bytes(result.near_optimal), "near_optimal_solutions.csv", "text/csv")
    d3.download_button("Feasibility diagnostic CSV", csv_bytes(result.diagnostics), "feasibility_diagnostic.csv", "text/csv")


st.set_page_config(page_title="Biomass-to-Hydrogen Optimisation", layout="wide")
st.markdown(
    """
    <style>
    .block-container {max-width: 1680px; padding-top: 1.6rem; padding-bottom: 3rem;}
    h1 {color: #083a6a !important; font-size: clamp(2.2rem, 4vw, 3.8rem) !important;
        font-weight: 750 !important; letter-spacing: -0.035em; margin-bottom: 0.15rem !important;}
    [data-testid="stCaptionContainer"] p {font-size: 1.25rem; color: #4d596a;}
    h3 {color: #083a6a !important; font-size: 1.7rem !important; font-weight: 750 !important;
        margin-bottom: 1.45rem !important;}
    [data-testid="stTextInput"] label, [data-testid="stNumberInput"] label {
        color: #1c2d43 !important; font-size: 1.05rem !important; font-weight: 700 !important;}
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {
        border: 1px solid #aeb9c8 !important; border-radius: 9px !important; font-size: 1.1rem !important;
        min-height: 3.25rem; background: #fff !important;}
    [data-testid="stTextInput"] input::placeholder {color: #6b7280; opacity: 1;}
    .detail-note {color: #4d596a; font-size: 1.04rem; line-height: 1.48; margin: 1.25rem 0 0;}
    .closure-note {color: #4d596a; font-size: 1rem; margin: 1.25rem 0 0;}
    [data-testid="stButton"] button {background: #0969b5; border-radius: 8px; border: 0; font-weight: 700;
        font-size: 1.05rem; padding: 0.55rem 1.4rem;}
    [data-testid="stButton"] button:hover {background: #07558f;}
    </style>
    """,
    unsafe_allow_html=True,
)
st.title("Biomass-to-Hydrogen Process Optimisation")
st.caption("XGBoost-based, database-bounded screening of 4,471 operating-condition tuples for the minimum predicted LCOH.")

left, right = st.columns((1.3, 1.0), gap="large")
with left:
    with st.container(border=True):
        st.subheader("1. Biomass input")
        st.markdown(
            '<p class="detail-note">Enter the ultimate and proximate analyses of the biomass to be evaluated. '
            'The platform holds this composition fixed and uses XGBoost surrogate models to predict gas products and LCOH '
            'for each database-supported operating-condition tuple.</p>',
            unsafe_allow_html=True,
        )
        columns = st.columns(3)
        biomass_text = {}
        for index, name in enumerate(BIOMASS_FEATURES):
            unit = "MJ kg⁻¹" if name == "LHV" else "wt%"
            biomass_text[name] = columns[index % 3].text_input(
                f"{name} ({unit})", key=f"input_{name}", value=f"{EXAMPLE[name]:g}", placeholder="Enter value"
            )
        try:
            biomass = {name: float(value) for name, value in biomass_text.items()}
            elemental = sum(biomass[x] for x in ["C", "H", "O", "N", "S", "ASH"])
            proximate = biomass["ASH"] + biomass["VM"] + biomass["FC"]
            closure = f"Closure: C+H+O+N+S+ASH = {elemental:.2f} wt%; ASH+VM+FC = {proximate:.2f} wt%."
        except ValueError:
            biomass = None
            closure = "Closure: C+H+O+N+S+ASH = 0.00 wt%; ASH+VM+FC = 0.00 wt%."
        st.markdown(f'<p class="closure-note">{closure}</p>', unsafe_allow_html=True)

with right:
    with st.container(border=True):
        st.subheader("2. Product requirements")
        purity = st.number_input("Minimum H₂ purity (mol%)", min_value=0.1, max_value=100.0, value=99.0, step=0.1)
        production = st.number_input("Minimum H₂ production (kg h⁻¹)", min_value=0.0, value=50.0, step=1.0)
        tolerance = st.number_input("Cost tolerance for operating range (%)", min_value=0.0, value=1.0, step=0.5)
        st.markdown(
            '<p class="detail-note">CO, CO₂, CH₄, H₂ and captured carbon are predicted by surrogate models. Negative predicted gas '
            'flow rates are set to zero before H₂ purity is calculated from the predicted molar flow rates. All reported values are model predictions.</p>'
            '<p class="detail-note">If no feasible solution is predicted, the result page reports the separate maximum predicted purity '
            'and production values across the tested operation tuples, together with the conditions yielding each. These two extrema may occur at different conditions.</p>',
            unsafe_allow_html=True,
        )

if st.button("Run optimisation", type="primary"):
    if biomass is None:
        st.error("Enter a numeric value for C, H, O, N, S, ASH, VM, FC and LHV before running the optimisation.")
    else:
        engine = get_engine()
        with st.spinner("Predicting outcomes for 4,471 database-supported operating conditions…"):
            st.session_state.result = engine.optimise(biomass, purity, production, tolerance, enforce_mass_balance=True)

if "result" in st.session_state:
    show_result(st.session_state.result)
