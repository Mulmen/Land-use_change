"""Land use change carbon model (Sweden: Gotaland/Svealand, 50-year horizon).

Implements a stock-change approach:
- dC is annual change in carbon stocks (AGB, BGB, SOC).
- CO2e is computed from dC using 44/12.

Scenarios A-L follow the user's specification.
For D-F (forest -> dense urban with soil removed), both:
  (i) instantaneous removal of AGB, BGB, SOC (year 1), and
  (ii) foregone forest biomass growth (opportunity cost) for years 1..50
are included.

Default parameters are placeholders and should be replaced with Swedish datasets.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class LanduseParams:
    agb_eq_tC: float
    soc_eq_tC: Dict[str, float]
    k_soc: float
    k_agb: float
    root_shoot: float


@dataclass(frozen=True)
class ForestParams:
    mult_agb: float
    root_shoot: float
    soc_eq: Dict[str, float]
    k_soc: float


@dataclass
class ModelConfig:
    years: np.ndarray = dataclasses.field(default_factory=lambda: np.arange(1, 51))
    bonitets: np.ndarray = dataclasses.field(default_factory=lambda: np.arange(4, 16))
    zones: Tuple[str, str] = ("Gotaland", "Svealand")

    # Growth model calibration
    alpha_agb: float = 0.24
    age_ref: int = 50
    age0_existing_forest: int = 50
    agb_max_factor: float = 1.6
    p_age: float = 1.6

    zone_growth_mult: Dict[str, float] = dataclasses.field(default_factory=lambda: {"Gotaland": 1.0, "Svealand": 0.90})


def default_parameters() -> Tuple[Dict[str, LanduseParams], Dict[str, ForestParams]]:
    """Return default parameter dictionaries (edit to replace with empirical data)."""

    landuses = {
        "Dense urban (soil removed)": LanduseParams(agb_eq_tC=0.0, soc_eq_tC={"Gotaland": 0.0, "Svealand": 0.0}, k_soc=0.0, k_agb=0.0, root_shoot=0.0),
        "Urban green": LanduseParams(agb_eq_tC=5.0, soc_eq_tC={"Gotaland": 70.0, "Svealand": 85.0}, k_soc=0.03, k_agb=1.0, root_shoot=0.8),
        "Cropland": LanduseParams(agb_eq_tC=0.5, soc_eq_tC={"Gotaland": 65.0, "Svealand": 75.0}, k_soc=0.02, k_agb=1.8, root_shoot=2.0),
        "Pasture": LanduseParams(agb_eq_tC=1.5, soc_eq_tC={"Gotaland": 75.0, "Svealand": 90.0}, k_soc=0.03, k_agb=1.5, root_shoot=1.6),
        "Natural grass": LanduseParams(agb_eq_tC=1.0, soc_eq_tC={"Gotaland": 80.0, "Svealand": 95.0}, k_soc=0.03, k_agb=1.2, root_shoot=1.6),
    }

    forest_types = {
        "Deciduous": ForestParams(mult_agb=0.90, root_shoot=0.26, soc_eq={"Gotaland": 95.0, "Svealand": 115.0}, k_soc=0.03),
        "Conifer": ForestParams(mult_agb=1.00, root_shoot=0.32, soc_eq={"Gotaland": 90.0, "Svealand": 110.0}, k_soc=0.03),
        "Mixed": ForestParams(mult_agb=0.95, root_shoot=0.29, soc_eq={"Gotaland": 92.5, "Svealand": 112.5}, k_soc=0.03),
    }

    return landuses, forest_types


def forest_agb_stock_tC(cfg: ModelConfig, forest: ForestParams, bonitet: float, zone: str, age: float) -> float:
    """Saturating AGB stock curve (t C/ha)."""
    agb50 = cfg.alpha_agb * bonitet * cfg.age_ref * forest.mult_agb * cfg.zone_growth_mult[zone]
    agb_max = agb50 * cfg.agb_max_factor

    ratio = max(min(agb50 / agb_max, 0.999999), 1e-6)
    g = -np.log(1 - ratio ** (1 / cfg.p_age)) / cfg.age_ref
    return agb_max * (1 - np.exp(-g * age)) ** cfg.p_age


def forest_soc_stock_tC(forest: ForestParams, zone: str, age: float, soc0: float) -> float:
    soc_eq = forest.soc_eq[zone]
    return soc_eq - (soc_eq - soc0) * np.exp(-forest.k_soc * age)


def nonforest_stocks_tC(lu: LanduseParams, zone: str, age: float, soc0: float, agb0: float) -> Tuple[float, float, float]:
    agb_eq = lu.agb_eq_tC
    soc_eq = lu.soc_eq_tC[zone]
    agb = agb_eq - (agb_eq - agb0) * np.exp(-lu.k_agb * age) if lu.k_agb > 0 else agb_eq
    soc = soc_eq - (soc_eq - soc0) * np.exp(-lu.k_soc * age) if lu.k_soc > 0 else soc_eq
    bgb = agb * lu.root_shoot
    return agb, bgb, soc


def baseline_forest_biomass_deltas_tC(cfg: ModelConfig, forests: Dict[str, ForestParams], ftype: str, zone: str, bonitet_from: float) -> List[Tuple[float, float]]:
    f = forests[ftype]
    agb_prev = forest_agb_stock_tC(cfg, f, bonitet_from, zone, cfg.age0_existing_forest)
    bgb_prev = agb_prev * f.root_shoot

    deltas: List[Tuple[float, float]] = []
    for y in cfg.years:
        age = cfg.age0_existing_forest + y
        agb = forest_agb_stock_tC(cfg, f, bonitet_from, zone, age)
        bgb = agb * f.root_shoot
        deltas.append((agb - agb_prev, bgb - bgb_prev))
        agb_prev, bgb_prev = agb, bgb

    return deltas


def run_scenario(cfg: ModelConfig, landuses: Dict[str, LanduseParams], forests: Dict[str, ForestParams],
                 scenario: str, zone: str, bonitet_from: int, bonitet_to: int) -> pd.DataFrame:

    # Scenario mapping
    from_map = {"A": "Urban green", "B": "Cropland", "C": "Pasture", "D": "Deciduous", "E": "Conifer", "F": "Mixed"}
    to_map = {"G": "Deciduous", "H": "Conifer", "I": "Mixed", "J": "Natural grass", "K": "Pasture", "L": "Cropland"}

    years = cfg.years
    rows = []

    if scenario in from_map:
        from_lu = from_map[scenario]

        # Initial stocks (tC/ha)
        if from_lu in forests:
            f = forests[from_lu]
            agb0 = forest_agb_stock_tC(cfg, f, bonitet_from, zone, cfg.age0_existing_forest)
            bgb0 = agb0 * f.root_shoot
            soc0 = f.soc_eq[zone]
        else:
            lu = landuses[from_lu]
            agb0 = lu.agb_eq_tC
            bgb0 = agb0 * lu.root_shoot
            soc0 = lu.soc_eq_tC[zone]

        baseline = baseline_forest_biomass_deltas_tC(cfg, forests, from_lu, zone, bonitet_from) if scenario in ("D", "E", "F") else None

        cum_co2 = 0.0
        for i, y in enumerate(years):
            d_agb = -agb0 if y == 1 else 0.0
            d_bgb = -bgb0 if y == 1 else 0.0
            d_soc = -soc0 if y == 1 else 0.0

            if baseline is not None:
                b_agb, b_bgb = baseline[i]
                d_agb += -b_agb
                d_bgb += -b_bgb

            kgC_agb = d_agb * 1000
            kgC_bgb = d_bgb * 1000
            kgC_soc = d_soc * 1000
            kgC_total = kgC_agb + kgC_bgb + kgC_soc

            kgCO2 = -kgC_total * (44 / 12)
            cum_co2 += kgCO2

            rows.append({
                "Scenario": scenario,
                "Zone": zone,
                "Bonitet_from": int(bonitet_from),
                "Bonitet_to": int(bonitet_to),
                "Year": int(y),
                "dC_AGB_kgC_ha": kgC_agb,
                "dC_BGB_kgC_ha": kgC_bgb,
                "dC_SOC_kgC_ha": kgC_soc,
                "dC_total_kgC_ha": kgC_total,
                "CO2e_kgCO2_ha": kgCO2,
                "CO2e_cum_kgCO2_ha": cum_co2,
            })

        return pd.DataFrame(rows)

    # G-L
    to_lu = to_map[scenario]
    agb_prev = bgb_prev = soc_prev = 0.0
    cum_co2 = 0.0
    for y in years:
        if to_lu in forests:
            f = forests[to_lu]
            agb = forest_agb_stock_tC(cfg, f, bonitet_to, zone, y)
            bgb = agb * f.root_shoot
            soc = forest_soc_stock_tC(f, zone, y, soc0=0.0)
        else:
            lu = landuses[to_lu]
            agb, bgb, soc = nonforest_stocks_tC(lu, zone, y, soc0=0.0, agb0=0.0)

        d_agb, d_bgb, d_soc = agb - agb_prev, bgb - bgb_prev, soc - soc_prev
        agb_prev, bgb_prev, soc_prev = agb, bgb, soc

        kgC_total = (d_agb + d_bgb + d_soc) * 1000
        kgCO2 = -kgC_total * (44 / 12)
        cum_co2 += kgCO2

        rows.append({
            "Scenario": scenario,
            "Zone": zone,
            "Bonitet_from": int(bonitet_from),
            "Bonitet_to": int(bonitet_to),
            "Year": int(y),
            "dC_AGB_kgC_ha": d_agb * 1000,
            "dC_BGB_kgC_ha": d_bgb * 1000,
            "dC_SOC_kgC_ha": d_soc * 1000,
            "dC_total_kgC_ha": kgC_total,
            "CO2e_kgCO2_ha": kgCO2,
            "CO2e_cum_kgCO2_ha": cum_co2,
        })

    return pd.DataFrame(rows)
