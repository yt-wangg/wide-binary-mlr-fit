"""Input catalogue and sample definition.

The input table ``data/wide_binaries.fits`` holds one row per pair of the El-Badry et al. (2021) catalogue after the
cuts of Table 1 of the paper except the three that use Gaia DR4 quantities (u/sigma_u > 3 with the inflated
uncertainties and the bound-orbit cut on the DR4 u, which are applied here; the DR4 solution type is a cut of the
table).  Proper motions, u and sigma_u are from DR4; distances and photometry from DR3.  The row index is the
identifier of a pair throughout the pipeline.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from astropy.table import Table

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "wide_binaries.fits"

MG_DOMAIN = (3.5, 13.5)          # absolute-magnitude domain of the relation
SNR_CUT = 3.0                    # u / sigma_u > 3 with the inflated sigma_u
MAX_R_CHANCE = 0.01              # R_chance_align of the MLR sample
ORBIT_CUT_U = 65.9525            # u at Delta mu = Delta mu_orb (El-Badry et al. 2021), km/s au^1/2
ORBIT_CUT_NSIGMA = 2.0
# Gaia DR4 uncertainty inflation (Sect. 2.3 of the paper): robust width of the parallax differences within pairs,
# 1.101 for separations of 4 arcsec and more, times 1.104 below 4 arcsec
DR4_INFLATION = dict(f=1.101, close_factor=1.104, close_sep_arcsec=4.0)


def read_table(path=DATA) -> Table:
    return Table.read(path)


def col(table, name, rows=None):
    x = np.asarray(table[name], dtype=np.float64)
    return x if rows is None else x[rows]


def distance_pc(table):
    """One distance per pair from the DR3 parallax of the primary corrected for the Lindegren et al. (2021) zero point
    (column parallax_zpt1, computed with the gaiadr3-zeropoint package)."""
    return 1000.0 / (col(table, "parallax1_dr3") - col(table, "parallax_zpt1"))


def sigma_u_inflation(table, rows):
    """Factor applied to sigma_u: the DR4 inflation, the same for both stars of a pair."""
    c = DR4_INFLATION
    sep = col(table, "sep_arcsec", rows)
    return c["f"] * np.where(sep < c["close_sep_arcsec"], c["close_factor"], 1.0)


def pairs(table) -> dict:
    """Quantities of all pairs with valid inputs, in row order.

    u and sigma_u are rescaled from the catalogue units (raw DR4 parallax of the primary) to the zero-point-corrected
    distance, u ~ d^(3/2); M_G = G + 5 - 5 log10 d - A_G for both stars.
    """
    n = len(table)
    rows = np.arange(n, dtype=np.int64)
    d = distance_pc(table)
    scale = (d * col(table, "parallax1") / 1000.0) ** 1.5
    absg = np.column_stack([col(table, f"phot_g_mean_mag{k}") + 5.0 - 5.0 * np.log10(d) - col(table, f"a_g_edhf_{k}")
                            for k in (1, 2)])
    feh = np.column_stack([col(table, "feh_jcaps_1"), col(table, "feh_jcaps_2")])
    feh_sigma = np.column_stack([col(table, "jc_sigma_m_h_1"), col(table, "jc_sigma_m_h_2")])
    u = col(table, "u") * scale
    u_sigma = col(table, "u_sigma") * scale
    valid = (np.all(np.isfinite(absg), 1) & np.all(np.isfinite(feh), 1) & np.all(np.isfinite(feh_sigma), 1)
             & np.isfinite(u) & np.isfinite(u_sigma) & np.all(feh_sigma > 0, 1) & (u > 0) & (u_sigma > 0)
             & np.all((absg >= MG_DOMAIN[0]) & (absg <= MG_DOMAIN[1]), 1))
    out = dict(rows=rows, d_pc=d, absg=absg, feh=feh, feh_sigma=feh_sigma, u=u, u_sigma=u_sigma)
    return {k: v[valid] for k, v in out.items()}


def metallicity_sample(table) -> dict:
    """Sample of Stage 1 and of the hidden-companion simulation: valid pairs with u/sigma_u > 3 for the inflated
    sigma_u and R_chance_align <= 0.01 (38 108 pairs), with the projected separation and apparent magnitudes."""
    p = pairs(table)
    p["u_sigma"] = p["u_sigma"] * sigma_u_inflation(table, p["rows"])
    keep = (p["u"] / p["u_sigma"] > SNR_CUT) & (col(table, "R_chance_align", p["rows"]) <= MAX_R_CHANCE)
    p = {k: v[keep] for k, v in p.items()}
    p["s_au"] = col(table, "sep_arcsec", p["rows"]) * p["d_pc"]
    p["g_app"] = np.column_stack([col(table, "phot_g_mean_mag1", p["rows"]), col(table, "phot_g_mean_mag2", p["rows"])])
    return p


def orbit_upper(table, rows):
    """Upper limit U_j on u from the bound-orbit criterion of the catalogue, u_cat < 65.95 + 2 sigma_u,cat, re-applied
    to the DR4 quantities without inflation (catalogue units, raw DR4 parallax of the primary) and converted to the
    zero-point-corrected distance."""
    u_cat, s_cat = col(table, "u", rows), col(table, "u_sigma", rows)
    upper = np.maximum(ORBIT_CUT_U + ORBIT_CUT_NSIGMA * s_cat, u_cat * (1.0 + 1e-9))
    d = distance_pc(table)[rows]
    return upper * (d * col(table, "parallax1", rows) / 1000.0) ** 1.5


def mlr_sample(table, metallicity_rows=None) -> dict:
    """Sample of the MLR fit: the metallicity sample without the pairs above the bound-orbit limit on the DR4 u
    (37 746 pairs), with the upper limit U_j of each pair and its index in the metallicity sample (``pos``)."""
    p = metallicity_sample(table)
    if metallicity_rows is not None and not np.array_equal(p["rows"], metallicity_rows):
        raise ValueError("The metallicity posterior does not belong to this sample; rerun step 2.")
    p["pos"] = np.arange(p["rows"].size)
    keep = col(table, "u", p["rows"]) < ORBIT_CUT_U + ORBIT_CUT_NSIGMA * col(table, "u_sigma", p["rows"])
    p = {k: v[keep] for k, v in p.items()}
    p["u_upper"] = orbit_upper(table, p["rows"])
    return p
