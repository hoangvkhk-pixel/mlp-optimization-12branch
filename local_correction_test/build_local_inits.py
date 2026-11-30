"""Builds the local initial populations (60 per branch) around the best surrogate design of each case (builder; results are shipped in init_local_*)."""
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.abspath(__file__))
SRC = "D:/OptimizationNewMLP/opt_rerun_20261112/mlp_opt_portable_20261112/mlp_opt_allcases_portable_20261113"
REP = json.load(open("D:/OptimizationNewMLP/opt_rerun_20261112/analysis_mlp_cases_20261116/avl_repair_designs.json"))
sys.path.insert(0, ROOT + "/src")
from problem_v2_spec import INPUT_COLS_V2
from run_12branches_new20 import branch_bounds
from original12_branching import BRANCHES
COLS = {"mtow": "mtow_out", "qt": "q_g_per_ton_km"}
N, S1, S2 = 60, 0.03, 0.08
rng = np.random.default_rng(20261120)
manifest = []
for obj, col in COLS.items():
    os.environ["NEW20_FIXED_H"] = "500" if obj == "qt" else ""
    out = f"{ROOT}/init_local_{obj}"; os.makedirs(out, exist_ok=True)
    for br in BRANCHES:
        b = br.name
        root = f"{SRC}/gen_mlp_{obj}_np140_s20261112"
        s = json.load(open(f"{root}/{b}/branch_summary.json")); g = s["last_generation"]
        info = pd.read_excel(f"{root}/{b}/info_aircraft_{g}.xlsx"); P = pd.read_excel(f"{root}/{b}/Px_{g}.xlsx")
        pc = np.load(f"{root}/{b}/penalty_components_{g}.npy")
        i = int(np.argmin(np.where(pc[:, 0] <= 1e-9, info[col].values, np.inf)))
        best = np.array([float(P[k][i]) for k in INPUT_COLS_V2])
        bd = branch_bounds(br); lo, hi = bd[:, 0], bd[:, 1]; span = hi - lo
        best = np.clip(best, lo, hi)
        pop = [best]
        rep = REP.get(f"MLP_design|{obj}|{b}")
        if rep:
            pop.append(np.clip(np.array([rep["cand"][k] for k in INPUT_COLS_V2]), lo, hi))
        while len(pop) < N:
            sg = S1 if len(pop) % 2 == 0 else S2
            pop.append(np.clip(best + rng.normal(0, sg, 20) * span, lo, hi))
        arr = np.array(pop, dtype=np.float32)
        np.save(f"{out}/{b}_initial_population_{N}.npy", arr)
        manifest.append(dict(problem=obj, branch=b, mlp_best_obj=float(info[col][i]), has_repaired=bool(rep), n=N))
pd.DataFrame(manifest).to_csv(f"{ROOT}/local_inits_manifest.csv", index=False)
for obj in COLS:
    pd.DataFrame(manifest)[lambda d: d.problem == obj].to_csv(f"{ROOT}/init_local_{obj}/manifest.csv", index=False)
print(pd.DataFrame(manifest).to_string())
