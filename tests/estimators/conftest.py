"""Shared simulated design for the Paper 3 estimator tests: every column equation (1) needs."""
import numpy as np
import pandas as pd
import pytest


def p3_design(rng: np.random.Generator, n: int = 4000, G: int = 150) -> pd.DataFrame:
    """People in G lost occupations with the fixed-effect columns of p3_dws.FE, weights, loss years
    in both periods and a standardized occupation exposure E (EP = E x Post)."""
    occ = rng.integers(0, G, n)
    E_occ = rng.normal(size=G)
    loss_year = rng.choice([2015, 2016, 2017, 2018, 2019, 2023, 2024, 2025], n)
    d = pd.DataFrame({
        "lost_occ2010": occ, "sector": rng.choice(list("abcde"), n), "loss_year": loss_year,
        "years_since": rng.integers(1, 4, n), "STATEFIP": rng.integers(0, 20, n),
        "age_bin": rng.choice(["a", "b", "c"], n), "sex": rng.integers(1, 3, n),
        "eth": rng.choice(["w", "b", "h"], n), "educ_g": rng.choice(["hs", "ba"], n),
        "married": rng.integers(0, 2, n), "tenure_bin": rng.choice(["t0", "t1"], n),
        "ft_lost": rng.integers(1, 3, n), "DWSUPPWT": rng.uniform(500, 3000, n)})
    d["post"] = (d.loss_year >= 2023).astype(int)
    d["E"] = E_occ[occ]
    d["EP"] = d.E * d.post
    return d


@pytest.fixture
def design():
    return p3_design
