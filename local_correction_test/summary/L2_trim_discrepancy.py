"""Trim discrepancy between the evaluator used inside SHADE (package trim: bilinear fit on four AVL points, one final AVL call) and the
re-evaluation used for the a posteriori assessment (same, followed by a Newton refinement of alpha and delta so that Cm = 0 and CL = CL_req).
Both evaluators are applied to (a) the best surrogate designs, (b) the repaired surrogate designs, (c) the best designs of the local AVL runs.
Run from PowerShell (AVL processes need the full memory of the session)."""
import json, os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

sys.path.insert(0, "D:/OptimizationNewMLP/opt_rerun_20261112/analysis_extra_AD_20261120")
import A_recheck_seeds as A  # exact-trim wrapper installed on import; A._orig_trim is the package trim
import new20_sizing_eval as nse
from A_recheck_seeds import INPUT_COLS_V2, BR, pitch_damping_omegaz, ev, backend, evaluate_candidate, INFO_COLS, info_of

H = "D:/OptimizationNewMLP/opt_rerun_20261112"
HERE = f"{H}/analysis_extra_AD_20261120"
LOC = f"{H}/avl_local_refine_20261120"
E = pd.read_csv(f"{HERE}/E_final_designs.csv")
RAW = {"mtow": "mtow_out", "qt": "q_g_per_ton_km"}
REFINED = nse.cruise_trim  # installed by A_recheck_seeds


def local_best(obj, b):
    root = f"{LOC}/gen_local_{obj}/{b}"
    g = json.load(open(f"{root}/branch_summary.json"))["last_generation"]
    info = pd.read_excel(f"{root}/info_aircraft_{g}.xlsx"); P = pd.read_excel(f"{root}/Px_{g}.xlsx")
    pc = np.load(f"{root}/penalty_components_{g}.npy")
    feas = pc[:, 0] <= 1e-9
    if not feas.any():
        return None
    i = int(np.argmin(np.where(feas, info[RAW[obj]].values, np.inf)))
    return {k: float(P[k][i]) for k in INPUT_COLS_V2}


jobs = []
for obj in ("mtow", "qt"):
    for b in BR:
        for kind in ("MLP_opt", "MLP_final"):
            e = E[(E.kind == kind) & (E.problem == obj) & (E.branch == b)].iloc[0]
            jobs.append((kind, obj, b, {k: float(e["in_" + k]) for k in INPUT_COLS_V2}))
        c = local_best(obj, b)
        if c is not None:
            jobs.append(("LOCAL_best", obj, b, c))
work = [(i, mode, j) for i, j in enumerate(jobs) for mode in ("package", "exact")]


def run(item):
    idx, mode, (kind, obj, b, cand) = item
    # the trim function is selected per call; the AVL calls of one job are made sequentially in this thread
    nse.cruise_trim = A._orig_trim if mode == "package" else REFINED
    t0 = time.time()
    avl = info_of(evaluate_candidate(dict(cand), backend, 9600000 + idx * 4 + (0 if mode == "package" else 1)))
    mzd = pitch_damping_omegaz(dict(cand), avl["center_mass"])
    a = lambda v: np.array([float(v)])
    pc = ev.pen_components(a(abs(avl["mz"])), a(avl["mx_beta"]), a(avl["my_beta"]), a(avl["cy"]), a(avl["delta_bal"]), a(avl["alpha_bal"]),
                           a(avl["A"]), 0.001, 0.6, -5.0, 5.0, -10.0, 10.0, 0.5, 1.2, a(mzd))
    return dict(kind=kind, mode=mode, problem=obj, branch=b, mz=avl["mz"], cy=avl["cy"], alpha=avl["alpha_bal"], delta=avl["delta_bal"], mtow=avl["mtow_out"],
                qT=avl["q_g_per_ton_km"], mz_omegaz=mzd, psi=float(pc[0][0]), sec=time.time() - t0)


if __name__ == "__main__":
    # Threads would race on the module-level trim function; use one worker per trim mode sequentially instead of mixing modes.
    rows = []
    for mode in ("package", "exact"):
        sub = [w for w in work if w[1] == mode]
        nse.cruise_trim = A._orig_trim if mode == "package" else REFINED
        with ThreadPoolExecutor(12) as ex:
            for r in ex.map(run, sub):
                rows.append(r)
        print(mode, "done", len(sub), flush=True)
    pd.DataFrame(rows).to_csv(f"{HERE}/L2_trim_discrepancy.csv", index=False)
    d = pd.DataFrame(rows)
    d["abs_mz"] = d.mz.abs()
    print(d.groupby(["kind", "mode"]).agg(n=("psi", "size"), mean_abs_mz=("abs_mz", "mean"), max_abs_mz=("abs_mz", "max"), n_feasible=("psi", lambda x: int((x <= 1e-9).sum()))).round(5).to_string())
    print("DONE")
