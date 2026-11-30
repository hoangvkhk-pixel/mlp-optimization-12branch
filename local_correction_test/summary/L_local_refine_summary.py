"""Summary of the local AVL optimisation around the best surrogate design (avl_local_refine_20261120): no new evaluations."""
import json, sys
import numpy as np, pandas as pd
sys.path.insert(0, "D:/OptimizationNewMLP/opt_rerun_20261112/mlp_opt_portable_20261112/mlp_opt_allcases_portable_20261113/src")
from problem_v2_spec import INPUT_COLS_V2, BOUNDS_V2

H = "D:/OptimizationNewMLP/opt_rerun_20261112"
HERE = f"{H}/analysis_extra_AD_20261120"
LOC = f"{H}/avl_local_refine_20261120"
BR = ["normal_1_1", "normal_1_2", "normal_1_3", "normal_2_1", "normal_2_2", "normal_2_3", "normal_3_1", "normal_3_2", "normal_3_3", "duck_1_x", "duck_2_x", "duck_3_x"]
COL = {"mtow": "out_mtow_out", "qt": "out_q_g_per_ton_km"}
RAW = {"mtow": "mtow_out", "qt": "q_g_per_ton_km"}
E = pd.read_csv(f"{HERE}/E_final_designs.csv")
span = np.array([BOUNDS_V2[c][1] - BOUNDS_V2[c][0] for c in INPUT_COLS_V2], float)
span[span == 0] = 1.0
rows = []
for obj in ("mtow", "qt"):
    for b in BR:
        root = f"{LOC}/gen_local_{obj}/{b}"
        s = json.load(open(f"{root}/branch_summary.json")); g = s["last_generation"]
        info = pd.read_excel(f"{root}/info_aircraft_{g}.xlsx"); P = pd.read_excel(f"{root}/Px_{g}.xlsx")
        pc = np.load(f"{root}/penalty_components_{g}.npy")
        feas = pc[:, 0] <= 1e-9
        r = dict(problem=obj, branch=b, gens=g, evals=s["evaluations"], hours=s["seconds_total"] / 3600, nfeas_final=int(feas.sum()), pop=len(pc))
        if feas.any():
            i = int(np.argmin(np.where(feas, info[RAW[obj]].values, np.inf)))
            r["local_obj"] = float(info[RAW[obj]][i]); r["local_psi"] = float(pc[i, 0])
            xl = np.array([float(P[k][i]) for k in INPUT_COLS_V2])
        else:
            i = int(np.argmin(pc[:, 0])); r["local_obj"] = np.nan; r["local_psi"] = float(pc[i, 0]); xl = None
            r["best_infeasible_obj"] = float(info[RAW[obj]][i])
        for kind in ("AVL_opt", "MLP_opt", "MLP_recheck", "MLP_final"):
            e = E[(E.kind == kind) & (E.problem == obj) & (E.branch == b)].iloc[0]
            r[kind + "_obj"] = float(e[COL[obj]]); r[kind + "_psi"] = float(e.psi)
            if kind == "MLP_opt" and xl is not None:
                xm = np.array([float(e["in_" + k]) for k in INPUT_COLS_V2])
                r["dx_rms_vs_MLP_opt"] = float(np.sqrt(np.mean(((xl - xm) / span) ** 2)))
        rows.append(r)
d = pd.DataFrame(rows)
d["local_vs_MLP_final_pct"] = 100 * (d.local_obj / d.MLP_final_obj - 1)
d["local_vs_MLP_recheck_pct"] = 100 * (d.local_obj / d.MLP_recheck_obj - 1)
d["local_vs_AVLcampaign_pct"] = 100 * (d.local_obj / d.AVL_opt_obj - 1)
d.to_csv(f"{HERE}/L_local_refine_summary.csv", index=False)
pd.set_option("display.width", 260)
for obj in ("mtow", "qt"):
    s = d[d.problem == obj]
    print("==", obj)
    print(s[["branch", "gens", "evals", "hours", "nfeas_final", "local_obj", "local_psi", "MLP_opt_obj", "MLP_recheck_obj", "MLP_recheck_psi", "MLP_final_obj", "MLP_final_psi", "AVL_opt_obj", "local_vs_MLP_final_pct", "local_vs_AVLcampaign_pct", "dx_rms_vs_MLP_opt"]].round(3).to_string(index=False))
    f = s.local_obj.notna()
    print("feasible with AVL after local run: %d/12 ; MLP_recheck feasible %d ; MLP_final feasible %d" % (f.sum(), (s.MLP_recheck_psi <= 1e-9).sum(), (s.MLP_final_psi <= 1e-9).sum()))
    print("mean local vs MLP_final %.2f%% ; vs AVL campaign %.2f%% (feasible only) ; total hours %.1f ; evals %d" % (s.local_vs_MLP_final_pct.mean(), s.local_vs_AVLcampaign_pct.mean(), s.hours.sum(), s.evals.sum()))
