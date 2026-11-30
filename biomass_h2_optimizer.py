"""Database-bounded constrained optimisation for biomass-to-hydrogen operation.

The engine deliberately searches only the distinct operating tuples already
present in Excel-03.  This is a finite, auditable design space (4,471 tuples),
not an unconstrained extrapolation by a genetic algorithm.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping
import gc

import joblib
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
BIOMASS_FEATURES = ["C", "H", "O", "N", "S", "ASH", "VM", "FC", "LHV"]
OPERATING_FEATURES = ["Drying", "G_agent_V", "G_temp", "water_V", "CaO_V", "Sorp_temp"]
FEATURES = BIOMASS_FEATURES + OPERATING_FEATURES
GAS_TARGETS = ["Captured C", "CO", "CO2", "CH4", "H2"]


class _ANNGasHead:
    """Expose one head of the jointly trained Keras gas ANN as ``predict``."""

    def __init__(self, model, x_scaler, y_scaler, index: int):
        self.model = model
        self.x_scaler = x_scaler
        self.y_scaler = y_scaler
        self.index = index

    def predict(self, x) -> np.ndarray:
        scaled_x = self.x_scaler.transform(np.asarray(x, dtype=np.float32))
        scaled_y = self.model.predict(scaled_x, batch_size=8192, verbose=0)
        return self.y_scaler.inverse_transform(scaled_y)[:, self.index]


@dataclass
class OptimisationResult:
    status: str
    message: str
    optimal: pd.DataFrame
    near_optimal: pd.DataFrame
    operating_window: pd.DataFrame
    history: pd.DataFrame
    diagnostics: pd.DataFrame
    all_candidates: pd.DataFrame


def h2_purity_mol_percent(gases: pd.DataFrame) -> np.ndarray:
    denominator = gases["H2"] / 2.0 + gases["CO"] / 28.0 + gases["CO2"] / 44.0 + gases["CH4"] / 16.0
    return np.divide(gases["H2"] / 2.0, denominator, out=np.zeros(len(gases)), where=denominator > 0) * 100.0


class BiomassH2Optimiser:
    """Forward-surrogate evaluator and feasibility-first discrete optimiser."""

    def __init__(self, root: Path = ROOT, model_family: str = "xgb"):
        self.root = Path(root)
        if model_family not in {"xgb", "rf", "ann"}:
            raise ValueError("model_family must be 'xgb', 'rf' or 'ann'.")
        self.model_family = model_family
        # XGBoost is the web default: the six-model bundle is about 5 MB,
        # whereas the compact RF bundle is about 0.8 GB. RF remains available
        # for local reproducibility by passing model_family="rf".
        if model_family == "ann":
            model_dir = self.root / "model5_excel03_deployment_ann"
            # TensorFlow is loaded only for the ANN web version; RF/XGBoost
            # deployments remain lightweight and do not import this runtime.
            import tensorflow as tf
            joint = tf.keras.models.load_model(model_dir / "ann_gases.keras", compile=False)
            x_scaler = joblib.load(model_dir / "ann_gas_x_scaler.joblib")
            y_scaler = joblib.load(model_dir / "ann_gas_y_scaler.joblib")
            outputs = ["Captured C", "CO2", "CO", "CH4"]
            self.gas_models = {target: _ANNGasHead(joint, x_scaler, y_scaler, outputs.index(target))
                               for target in outputs}
            self.gas_models["H2"] = joblib.load(model_dir / "ann_H2.joblib")
            self.lcoh_model = joblib.load(model_dir / "ann_LCOH_H2ge50.joblib")
        else:
            model_dir = (self.root / "model4_excel03_deployment_xgb" if model_family == "xgb"
                         else self.root / "model2_excel03_deployment_rf16")
            prefix = "xgb" if model_family == "xgb" else "rf"
            self.gas_models = {
                target: joblib.load(
                    model_dir / (f"{prefix}_H2.joblib" if target == "H2" else f"{prefix}_{target.replace(' ', '_')}.joblib")
                )
                for target in GAS_TARGETS
            }
            # Fitted to ln(LCOH) within the defined H2 >= 50 kg/h applicability domain.
            self.lcoh_model = joblib.load(model_dir / f"{prefix}_LCOH_H2ge50.joblib")
        tuple_file = self.root / "model2_excel03_h2_comparison" / "operation_tuples.csv"
        if not tuple_file.exists():
            raise FileNotFoundError("operation_tuples.csv is missing. Run build_operation_tuple_cache.py once.")
        self.operations = pd.read_csv(tuple_file, usecols=OPERATING_FEATURES)
        self.bounds = pd.DataFrame({"minimum": self.operations.min(), "maximum": self.operations.max()})
        self._light_prediction_cache: dict[tuple[float, ...], pd.DataFrame] = {}
        self._full_model_dir = self.root / "model2_excel03_h2_comparison"
        self._full_lcoh = self.root / "model2_excel03_lcoh_comparison" / "RandomForest_LCOH_H2ge50.joblib"
        self.full_recheck_n = 50

    def _light_candidates(self, biomass: Mapping[str, float]) -> pd.DataFrame:
        key = tuple(round(float(biomass[k]), 6) for k in BIOMASS_FEATURES)
        cached = self._light_prediction_cache.get(key)
        if cached is not None:
            return cached.copy()
        fixed = pd.DataFrame(np.tile(pd.Series(biomass)[BIOMASS_FEATURES].to_numpy(float), (len(self.operations), 1)), columns=BIOMASS_FEATURES)
        x = pd.concat([fixed, self.operations], axis=1)[FEATURES]
        gases = pd.DataFrame({t: np.maximum(np.asarray(self.gas_models[t].predict(x), float), 0.0) for t in GAS_TARGETS})
        c = pd.concat([x, gases], axis=1)
        c["H2_purity_mol_percent"] = h2_purity_mol_percent(gases)
        c["LCOH_USD_per_kg_H2"] = np.exp(np.asarray(self.lcoh_model.predict(x), float))
        c["valid_LCOH_prediction"] = np.isfinite(c["LCOH_USD_per_kg_H2"]) & (c["LCOH_USD_per_kg_H2"] > 0)
        self._light_prediction_cache[key] = c.copy()
        return c

    @staticmethod
    def validate_biomass(biomass: Mapping[str, float], tolerance: float = 0.15, strict_balance: bool = True) -> list[str]:
        b = pd.Series(biomass, dtype=float)
        errors = []
        missing = [key for key in BIOMASS_FEATURES if key not in b.index or not np.isfinite(b.get(key, np.nan))]
        if missing:
            return [f"Missing or non-numeric biomass inputs: {', '.join(missing)}."]
        if (b[BIOMASS_FEATURES] < 0).any():
            errors.append("All biomass properties must be non-negative.")
        if b["LHV"] <= 0:
            errors.append("LHV must be greater than zero.")
        if strict_balance:
            elemental = b[["C", "H", "O", "N", "S", "ASH"]].sum()
            proximate = b[["ASH", "VM", "FC"]].sum()
            if abs(elemental - 100.0) > tolerance:
                errors.append(f"Elemental balance is {elemental:.2f} wt%, not 100 ± {tolerance:g} wt%.")
            if abs(proximate - 100.0) > tolerance:
                errors.append(f"Dry-basis proximate balance (ASH + VM + FC) is {proximate:.2f} wt%, not 100 ± {tolerance:g} wt%.")
        return errors

    def _restricted_operations(self, bounds: Mapping[str, tuple[float, float]] | None) -> pd.DataFrame:
        operations = self.operations.copy()
        if bounds is None:
            return operations
        for feature in OPERATING_FEATURES:
            lower, upper = bounds.get(feature, (self.bounds.loc[feature, "minimum"], self.bounds.loc[feature, "maximum"]))
            if lower > upper:
                raise ValueError(f"Lower bound exceeds upper bound for {feature}.")
            if lower < self.bounds.loc[feature, "minimum"] or upper > self.bounds.loc[feature, "maximum"]:
                raise ValueError(f"{feature} must remain inside the database range "
                                 f"[{self.bounds.loc[feature, 'minimum']}, {self.bounds.loc[feature, 'maximum']}].")
            operations = operations.loc[operations[feature].between(lower, upper)]
        return operations.reset_index(drop=True)

    def optimise(
        self,
        biomass: Mapping[str, float],
        min_purity_percent: float = 99.0,
        min_production_kg_h: float = 50.0,
        cost_tolerance_percent: float = 1.0,
        operating_bounds: Mapping[str, tuple[float, float]] | None = None,
        enforce_mass_balance: bool = True,
    ) -> OptimisationResult:
        errors = self.validate_biomass(biomass, strict_balance=enforce_mass_balance)
        if errors:
            return OptimisationResult("invalid_input", " ".join(errors), pd.DataFrame(), pd.DataFrame(),
                                      pd.DataFrame(), pd.DataFrame(), pd.DataFrame({"error": errors}), pd.DataFrame())
        if not 0 < min_purity_percent <= 100:
            raise ValueError("Minimum H2 purity must be in (0, 100].")
        if min_production_kg_h < 0 or cost_tolerance_percent < 0:
            raise ValueError("Minimum production and cost tolerance must be non-negative.")

        operations = self._restricted_operations(operating_bounds)
        if operations.empty:
            return OptimisationResult("infeasible", "No database operation tuple remains after applying the selected bounds.",
                                      pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame())

        # The web interface always searches the complete, fixed operation
        # catalogue. Cache its six XGBoost predictions by biomass composition so
        # changing only product constraints is effectively instantaneous.
        if operating_bounds is None:
            candidates = self._light_candidates(biomass)
        else:
            fixed_biomass = pd.DataFrame(
                np.tile(pd.Series(biomass)[BIOMASS_FEATURES].to_numpy(float), (len(operations), 1)),
                columns=BIOMASS_FEATURES,
            )
            x = pd.concat([fixed_biomass, operations], axis=1)[FEATURES]
            gas_predictions = {target: np.asarray(self.gas_models[target].predict(x), dtype=float) for target in GAS_TARGETS}
            if any((~np.isfinite(values)).any() for values in gas_predictions.values()):
                raise RuntimeError("A gas surrogate returned a non-finite prediction; optimisation was stopped.")
            gases = pd.DataFrame({target: np.maximum(values, 0.0) for target, values in gas_predictions.items()})
            candidates = pd.concat([x, gases], axis=1)
            candidates["H2_purity_mol_percent"] = h2_purity_mol_percent(gases)
            candidates["LCOH_USD_per_kg_H2"] = np.exp(np.asarray(self.lcoh_model.predict(x), dtype=float))
            candidates["valid_LCOH_prediction"] = np.isfinite(candidates["LCOH_USD_per_kg_H2"]) & (candidates["LCOH_USD_per_kg_H2"] > 0.0)
        candidates = candidates.copy()
        candidates["purity_violation_percent"] = np.maximum(0.0, min_purity_percent - candidates["H2_purity_mol_percent"])
        candidates["production_violation_kg_h"] = np.maximum(0.0, min_production_kg_h - candidates["H2"])
        candidates["normalised_constraint_violation"] = (
            candidates["purity_violation_percent"] / min_purity_percent
            + candidates["production_violation_kg_h"] / max(min_production_kg_h, 1.0)
        )
        candidates["feasible"] = (candidates["purity_violation_percent"] == 0) & (candidates["production_violation_kg_h"] == 0) & candidates["valid_LCOH_prediction"]
        candidates["candidate_id"] = np.arange(1, len(candidates) + 1)

        # Auditable equivalent of a search history for the finite candidate set.
        ordered = candidates.sort_values("candidate_id").reset_index(drop=True)
        history_rows = []
        for generation, stop in enumerate(range(min(250, len(ordered)), len(ordered) + 250, 250), start=1):
            checked = ordered.iloc[:stop]
            feasible_checked = checked.loc[checked["feasible"]]
            history_rows.append({
                "generation": generation,
                "candidates_evaluated": len(checked),
                "feasible_fraction": len(feasible_checked) / len(checked),
                "best_feasible_LCOH_USD_per_kg_H2": feasible_checked["LCOH_USD_per_kg_H2"].min() if len(feasible_checked) else np.nan,
            })
        history = pd.DataFrame(history_rows)
        feasible = candidates.loc[candidates["feasible"]].copy()
        diagnostic = pd.DataFrame([{
            "candidate_operation_tuples_evaluated": len(candidates),
            "feasible_solutions": len(feasible),
            "maximum_achievable_H2_purity_mol_percent": candidates["H2_purity_mol_percent"].max(),
            "maximum_achievable_H2_production_kg_h": candidates["H2"].max(),
            "maximum_H2_purity_at_required_production_mol_percent": (
                candidates.loc[candidates["H2"] >= min_production_kg_h, "H2_purity_mol_percent"].max()
                if (candidates["H2"] >= min_production_kg_h).any() else np.nan
            ),
            "maximum_H2_production_at_required_purity_kg_h": (
                candidates.loc[candidates["H2_purity_mol_percent"] >= min_purity_percent, "H2"].max()
                if (candidates["H2_purity_mol_percent"] >= min_purity_percent).any() else np.nan
            ),
            "minimum_normalised_constraint_violation": candidates["normalised_constraint_violation"].min(),
            "minimum_required_H2_purity_mol_percent": min_purity_percent,
            "minimum_required_H2_production_kg_h": min_production_kg_h,
        }])
        if feasible.empty:
            nearest = candidates.sort_values(["normalised_constraint_violation", "LCOH_USD_per_kg_H2"]).head(1)
            return OptimisationResult(
                "infeasible",
                "No feasible solution was predicted under the selected purity and production constraints.",
                nearest, pd.DataFrame(), pd.DataFrame(), history, diagnostic, candidates,
            )

        optimal = feasible.sort_values(["LCOH_USD_per_kg_H2", "H2"], ascending=[True, False]).head(1).copy()
        threshold = optimal.iloc[0]["LCOH_USD_per_kg_H2"] * (1.0 + cost_tolerance_percent / 100.0)
        near = feasible.loc[feasible["LCOH_USD_per_kg_H2"] <= threshold].sort_values("LCOH_USD_per_kg_H2").copy()
        rows = []
        for feature in OPERATING_FEATURES:
            series = near[feature]
            rows.append({"operating_variable": feature, "database_min": self.bounds.loc[feature, "minimum"],
                         "database_max": self.bounds.loc[feature, "maximum"], "near_optimal_min": series.min(),
                         "p25": series.quantile(.25), "median": series.median(),
                         "optimal": optimal.iloc[0][feature], "p75": series.quantile(.75), "near_optimal_max": series.max()})
        return OptimisationResult(
            "feasible",
            (f"A feasible operating condition with the minimum predicted LCOH was identified. "
             f"{len(near)} predicted solutions satisfy the product constraints and are within "
             f"{cost_tolerance_percent:g}% of the minimum predicted LCOH."),
            optimal, near, pd.DataFrame(rows), history, diagnostic, candidates,
        )

    @staticmethod
    def save(result: OptimisationResult, directory: Path, biomass: Mapping[str, float], settings: Mapping[str, float]) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([{**biomass, **settings}]).to_csv(directory / "input_biomass_and_constraints.csv", index=False, encoding="utf-8-sig")
        result.optimal.to_csv(directory / "optimal_solution.csv", index=False, encoding="utf-8-sig")
        result.near_optimal.to_csv(directory / "near_optimal_solutions.csv", index=False, encoding="utf-8-sig")
        result.operating_window.to_csv(directory / "recommended_operating_window.csv", index=False, encoding="utf-8-sig")
        result.history.to_csv(directory / "optimization_history.csv", index=False, encoding="utf-8-sig")
        result.diagnostics.to_csv(directory / "infeasibility_diagnostic.csv", index=False, encoding="utf-8-sig")
