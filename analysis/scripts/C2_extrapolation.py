"""Run C (part 2): MLP error versus AVL for design vectors drawn from the optimiser search space, split by reference area S_ref (data domain 1-50 m2 vs outside)."""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

PKG = "D:/OptimizationNewMLP/opt_rerun_20261112/aug500_portable_20261126"
OUT = "D:/OptimizationNewMLP/opt_rerun_20261112/analysis_500k_20261127"
os.chdir(PKG)
os.environ.update({"NEW20_BACKEND": "mlp", "NEW20_MODEL_DIR_NORMAL": "models/aero_mlp_normal_merged_500k", "NEW20_MODEL_DIR_DUCK": "models/aero_mlp_duck_merged_500k",
                   "AUTO_FULL_ROOT": OUT + "/runs_C2", "TF_ENABLE_ONEDNN_OPTS": "0"})
sys.path.insert(0, PKG + "/src"); sys.path.insert(0, PKG + "/avl_optimize_portable/src_avl_full")
from new20_sizing_eval import AvlBackend, SplitMlpBackend, INPUT_COLS_V2, with_secondary_inputs

BR = ["normal_1_1", "normal_1_2", "normal_1_3", "normal_2_1", "normal_2_2", "normal_2_3", "normal_3_1", "normal_3_2", "normal_3_3", "duck_1_x", "duck_2_x", "duck_3_x"]
rng = np.random.default_rng(20261120)
pool = []
for b in BR:
    P = np.load(f"{PKG}/init_mtow/{b}_initial_population_140.npy")
    for row in P:
        pool.append({k: float(row[j]) for j, k in enumerate(INPUT_COLS_V2)} | {"_branch": b})
S = np.array([r["m0"] / r["p0"] for r in pool])
idx_in = np.where(S <= 50)[0]; idx_out = np.where(S > 50)[0]
n = 150
pick = [("in domain (S_ref <= 50 m2)", int(i)) for i in rng.choice(idx_in, min(n, len(idx_in)), replace=False)] + \
       [("outside (S_ref > 50 m2)", int(i)) for i in rng.choice(idx_out, min(n, len(idx_out)), replace=False)]
print(len(pool), "pool;", len(idx_in), "in domain;", len(idx_out), "outside; evaluating", len(pick), flush=True)
mlp = SplitMlpBackend("models/aero_mlp_normal_merged_500k", "models/aero_mlp_duck_merged_500k")
avl = AvlBackend()
ALPHA, DELTA = 3.0, 0.0


def one(item):
    j, (grp, i) = item
    row = {k: v for k, v in pool[i].items() if not k.startswith("_")}
    case = with_secondary_inputs(row, row["m0"])
    try:
        cx, cy, mz, mx, my = avl.eval(case, ALPHA, DELTA, 9500000 + j)
    except Exception as e:
        return None
    return grp, case, (cx, cy, mz, mx, my)


rows = []
t0 = time.time()
with ThreadPoolExecutor(int(os.environ.get("C2_THREADS", "8"))) as ex:
    for res in ex.map(one, list(enumerate(pick))):
        if res is None:
            continue
        grp, case, a = res
        p = mlp.predict_outputs(case, ALPHA, DELTA)
        rows.append(dict(group=grp, S_ref=case["S_ref"], cx_avl=a[0], cx_mlp=p["cx"], cy_avl=a[1], cy_mlp=p["cy"], mz_avl=a[2], mz_mlp=p["mz_ref"],
                         K_avl=a[1] / a[0] if a[0] else np.nan, K_mlp=p["K"]))
df = pd.DataFrame(rows)
df.to_csv(OUT + "/C2_extrapolation_points.csv", index=False)
summ = []
for g, d in df.groupby("group"):
    for o in ("cx", "cy", "mz", "K"):
        e = (d[o + "_mlp"] - d[o + "_avl"]).abs()
        summ.append(dict(group=g, n=len(d), output=o, mae=e.mean(), median=e.median(), p95=e.quantile(0.95), mean_rel_pct=100 * (e / d[o + "_avl"].abs().clip(lower=1e-9)).median()))
S = pd.DataFrame(summ)
S.to_csv(OUT + "/C2_extrapolation_summary.csv", index=False)
print(S.round(5).to_string(index=False)); print("DONE %.0f s" % (time.time() - t0))
