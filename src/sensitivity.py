"""
Re-solve the annual MILP at each battery wear rate in C_DEG_VALUES.

Run after easy_model.py and hard_model.py. The existing baseline supplies
the C_DEG case. Other schedules go in results/sensitivity/ so they never
overwrite the baseline. The notebook reads these schedules without solving.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linprog, milp, LinearConstraint

from config import (
    C_DEG, C_DEG_VALUES, D_OFF, D_ON, DT, E_CAP, MIP_GAP,
    BOUND_LIMIT_S, MONTH_LIMITS_S, RESULTS_DIR, TIME_LIMIT_S,
)
from data_prep import build_dataset
from easy_model import EasyResult, load as load_easy
from hard_model import HardResult, _build_milp, load as load_hard, save, solve
from verify import check_hard


def result_path(c_deg: float) -> Path:
    """Each non-baseline wear rate has its own saved dispatch."""
    return RESULTS_DIR / "sensitivity" / f"hard_{c_deg:.5f}.pkl"


def refine(res: HardResult, time_limit_s: float) -> HardResult:
    """Improve a time-limited annual solution without relaxing any constraints.

    Monthly demand charges are independent. With energy and ramp conditions
    fixed at each join, a cheaper month can replace the original one. Only
    the full-year solver bound is valid for computing the final annual gap.
    """
    check_hard(res)
    best = deepcopy(res)
    for m, df in res.df.groupby("month"):
        mask = res.df["month"].values == m
        old  = (df["c"].values @ res.g[mask] * DT
                + D_OFF * res.pk_off[m - 1] + D_ON * res.pk_on[m - 1]
                + res.c_deg * (res.pc[mask] + res.pd[mask]).sum() * DT)
        try:
            part = solve(df, c_deg=res.c_deg, boundary=res,
                         mip_gap=MIP_GAP / 4, time_limit_s=time_limit_s)
        except RuntimeError as err:
            print(f"Keeping month {m}: {err}")
            continue
        if part.cost >= old - 1e-6:
            continue
        for name in ("g", "s", "pc", "pd", "uc", "ud"):
            getattr(best, name)[mask] = getattr(part, name)
        best.E[:-1][mask] = part.E[:-1]
        best.pk_off[m - 1] = part.pk_off[m - 1]
        best.pk_on[m - 1]  = part.pk_on[m - 1]
        print(f"Month {m:2d} saved ${old - part.cost:,.2f}", flush=True)

    best.energy_bill = float(res.df["c"].values @ best.g * DT)
    best.demand_bill = float(D_OFF * best.pk_off.sum() + D_ON * best.pk_on.sum())
    best.wear_bill   = float(res.c_deg * (best.pc + best.pd).sum() * DT)
    best.cost        = best.energy_bill + best.demand_bill + best.wear_bill
    lower_bound      = res.cost - abs(res.cost) * res.mip_gap
    best.mip_gap     = np.nan
    if np.isfinite(lower_bound) and best.cost > 0:
        best.mip_gap = max(0.0, best.cost - lower_bound) / best.cost
    if "refinement" not in res.status:
        best.status = res.status + " Monthly refinement applied."
    check_hard(best)
    return best


def monthly_bounds(res: HardResult) -> pd.DataFrame:
    """Bound the annual minimum by relaxing the links between months.

    Price the opening and closing energy at each join equally. These terms
    cancel for every feasible annual schedule. Dropping the inter-month
    energy and ramp constraints can only lower the minimum. Sum the monthly
    dual bounds, never the costs of the relaxed monthly schedules.
    """
    df = res.df
    obj, con, bounds, _, _ = _build_milp(df, res.c_deg)
    t = len(df)
    n_eq = 2 * t + 2
    # Use the LP relaxation's battery balance prices at the month ends.
    lp = linprog(obj, A_eq=con.A[:n_eq], b_eq=con.ub[:n_eq],
                 A_ub=con.A[n_eq:], b_ub=con.ub[n_eq:],
                 bounds=list(zip(bounds.lb, bounds.ub)), method="highs")
    if not lp.success:
        raise RuntimeError(f"Could not compute boundary prices: {lp.message}")
    ends = np.flatnonzero(np.diff(df["month"].values))
    price = np.r_[0.0, -lp.eqlin.marginals[t + ends], 0.0]

    rows = []
    for m, part in df.groupby("month"):
        obj, con, bounds, integer, idx = _build_milp(part, res.c_deg)
        t = len(part)
        obj[idx["i_E"]]     =  price[m - 1]
        obj[idx["i_E"] + t] = -price[m]
        # Keep only the original January opening and December closing conditions.
        keep = np.ones(len(con.ub), dtype=bool)
        keep[2 * t]     = m == 1
        keep[2 * t + 1] = m == 12
        relaxed = LinearConstraint(con.A[keep], con.lb[keep], con.ub[keep])
        result = milp(obj, integrality=integer, bounds=bounds, constraints=relaxed,
                      options={"time_limit": BOUND_LIMIT_S, "mip_rel_gap": MIP_GAP / 10})
        if result.status not in (0, 1) or result.mip_dual_bound is None:
            raise RuntimeError(f"No lower bound for month {m}: {result.message}")
        rows.append((m, price[m - 1], price[m], result.mip_dual_bound))
    return pd.DataFrame(rows, columns=["month", "opening_price", "closing_price", "lower_bound"])


def update_gap(res: HardResult, bounds: pd.DataFrame) -> None:
    """Keep the tighter valid lower bound without changing dispatch or solver status."""
    if (bounds["month"].tolist() != list(range(1, 13))
            or not np.isfinite(bounds["lower_bound"]).all()):
        raise ValueError("Expected a finite lower bound for every month")
    opening = bounds["opening_price"].values
    closing = bounds["closing_price"].values
    if opening[0] != 0 or closing[-1] != 0 or not np.array_equal(opening[1:], closing[:-1]):
        raise ValueError("Boundary energy prices must cancel across months")
    lower = bounds["lower_bound"].sum()
    if lower > res.cost + 1e-4:
        raise ValueError("Lower bound exceeds the feasible annual cost")
    gap = max(0.0, res.cost - lower) / res.cost
    if not np.isfinite(res.mip_gap) or gap < res.mip_gap:
        res.mip_gap = gap
        res.status += " Gap based on monthly dual bounds."
    bounds.to_csv(result_path(res.c_deg).with_suffix(".bounds.csv"), index=False)


def summarise(easy: EasyResult, hard: HardResult) -> pd.DataFrame:
    """Compare re-optimized dispatch with the baseline schedule at the same rate."""
    if hard.c_deg != C_DEG or not easy.df.equals(hard.df):
        raise ValueError("Re-run both baseline models on the same data first")

    base_tp = (hard.pc + hard.pd).sum() * DT
    rows = []
    for rate in C_DEG_VALUES:
        if rate == C_DEG:
            res = hard
        else:
            path = result_path(rate)
            if not path.exists():
                raise FileNotFoundError(f"Missing {path.name}. Run src/sensitivity.py first.")
            res = load_hard(path)

        if res.c_deg != rate or not res.df.equals(hard.df):
            raise ValueError(f"Stale result at {rate:.5f}. Re-run src/sensitivity.py.")
        check_hard(res)

        tp        = (res.pc + res.pd).sum() * DT
        curtailed = (res.df["S"].values - res.s).sum() * DT
        fixed     = hard.energy_bill + hard.demand_bill + rate * base_tp
        rows.append({
            "c_deg":           rate,
            "cost":            res.cost,
            "energy_bill":     res.energy_bill,
            "demand_bill":     res.demand_bill,
            "wear_bill":       res.wear_bill,
            "fixed_cost":      fixed,
            "price_realism":   res.cost - easy.cost,
            "throughput_kwh":  tp,
            "cycles":          tp / (2 * E_CAP),
            "curtailed_kwh":   curtailed,
            "peak_on_kw":      res.pk_on.max(),
            "peak_off_kw":     res.pk_off.max(),
            "status":          "Converged" if res.status_code == 0 else "Limit reached",
            "lower_bound":     res.cost - abs(res.cost) * res.mip_gap,
            "mip_gap":         res.mip_gap,
        })
    return pd.DataFrame(rows).sort_values("c_deg").reset_index(drop=True)


if __name__ == "__main__":
    df   = build_dataset()
    easy = load_easy()
    hard = load_hard()
    if not easy.df.equals(df) or not hard.df.equals(df) or hard.c_deg != C_DEG:
        raise ValueError("Inputs have changed. Re-run both baseline models first.")
    check_hard(hard)

    for rate in C_DEG_VALUES:
        if rate == C_DEG:
            continue
        print(f"Solving MILP at ${rate:.5f}/kWh ...", flush=True)
        res = solve(df, mip_gap=MIP_GAP, time_limit_s=TIME_LIMIT_S, c_deg=rate)
        if res.status_code == 1:
            for seconds in MONTH_LIMITS_S:
                res = refine(res, seconds)
                if res.mip_gap <= MIP_GAP:
                    break
            if not np.isfinite(res.mip_gap) or res.mip_gap > MIP_GAP:
                update_gap(res, monthly_bounds(res))
        check_hard(res)
        save(res, result_path(rate))
        print(f"  Cost ${res.cost:,.2f}  |  gap {res.mip_gap:.4%}  |  {res.status}")

    table = summarise(easy, hard)
    table.to_csv(RESULTS_DIR / "sensitivity.csv", index=False)
    print(table.to_string(index=False))
