"""AVL re-evaluation (exact trim) and feasibility repair of best MLP designs. Same procedure as used for the original MLP runs of the revision.

recheck(items, out_csv) with items = list of dict(key, problem, branch, cand, mlp_pred). Finished keys in out_csv are skipped, so it can be resumed.
For every design the full AVL information vector is stored for the exact-trim evaluation (columns rt_*) and for the repaired design (columns fin_*).
Must be started from cmd / PowerShell (not a bash shell), because of avl.exe.
"""
import json, os, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ.update({"NEW20_BACKEND": "avl", "NEW20_MISSION_L_KM": "3000", "NEW20_MAX_CY": "0.6", "NEW20_FIXEDPOINT": "0", "NEW20_PENALIZE_MZ": "1",
                   "NEW20_BIAS_MZ": "0.001", "NEW20_ENABLE_M0_FEEDBACK": "1", "NEW20_M0_SYNC_RELAX": "0.5", "NEW20_PENALIZE_MZ_OMEGAZ": "1",
                   "NEW20_MIN_MZ_OMEGAZ": "-20", "AUTO_FULL_ROOT": str(ROOT / "avl_runs_tmp")})
for k in ("NEW20_H_MIN", "NEW20_FIXED_H", "NEW20_CL_ON_REQUIRED", "NEW20_BETA_MARGIN"):
    os.environ.pop(k, None)
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "avl_optimize_portable" / "src_avl_full"))

(ROOT / "avl_runs_tmp").mkdir(exist_ok=True)  # AVL working folders are created inside it

import oper_ev_new20 as ev
import new20_sizing_eval as nse
from new20_sizing_eval import AvlBackend, INFO_COLS, INPUT_COLS_V2, evaluate_candidate, pitch_damping_omegaz

BR = ["normal_1_1", "normal_1_2", "normal_1_3", "normal_2_1", "normal_2_2", "normal_2_3",
      "normal_3_1", "normal_3_2", "normal_3_3", "duck_1_x", "duck_2_x", "duck_3_x"]
COL = {"mtow": "mtow_out", "qt": "q_g_per_ton_km"}


class RetryAvlBackend(AvlBackend):
    """Same AVL call; if avl.exe returns without writing its output file, the same call is repeated (each call starts in an emptied folder)."""
    retries = 0

    def eval(self, *args, **kwargs):
        for attempt in range(5):
            try:
                return super().eval(*args, **kwargs)
            except FileNotFoundError:
                if attempt == 4:
                    raise
                RetryAvlBackend.retries += 1
                time.sleep(0.5 * (attempt + 1))


backend = RetryAvlBackend()
_orig_trim = nse.cruise_trim


def refined_trim(case, be, kk):
    res = _orig_trim(case, be, kk)
    a, d, cg = res["alpha"], res["delta"], res["center_mass"]
    tgt = float(case["cy_req"])
    n = [0]

    def F(a_, d_):
        n[0] += 1
        _cx, cy, mz, _x, _y = be.eval(case, float(a_), float(d_), kk + 2000 + n[0], center_mass=cg)
        return np.array([mz, cy - tgt]), float(_cx), float(cy), float(mz)

    f0, cx0, cy0, mz0 = F(a, d)
    fa, *_ = F(a + 0.5, d)
    fd, *_ = F(a, d + 0.5)
    J = np.column_stack([(fa - f0) / 0.5, (fd - f0) / 0.5])
    x = np.array([a, d])
    f = f0
    cx, cy, mz = cx0, cy0, mz0
    for _ in range(6):
        if abs(f[0]) < 5e-5 and abs(f[1]) < 5e-4:
            break
        x = x - np.linalg.solve(J, f)
        f, cx, cy, mz = F(x[0], x[1])
    mx_beta, my_beta = nse.stability_beta(case, be, kk + 700, float(x[0]), float(x[1]), cg)
    res = dict(res)
    res.update(alpha=float(x[0]), delta=float(x[1]), cx=cx, cy=cy, mz=mz, mx_beta=float(mx_beta), my_beta=float(my_beta),
               K=float(cy / cx) if abs(cx) > 1e-12 else 0.0)
    return res


nse.cruise_trim = refined_trim


def best_design(branch_dir, problem):
    """Best feasible design of a finished MLP branch run: (design inputs, MLP information vector)."""
    g = json.load(open(Path(branch_dir) / "branch_summary.json"))["last_generation"]
    info = pd.read_excel(Path(branch_dir) / f"info_aircraft_{g}.xlsx")
    P = pd.read_excel(Path(branch_dir) / f"Px_{g}.xlsx")
    pc = np.load(Path(branch_dir) / f"penalty_components_{g}.npy")
    feas = pc[:, 0] <= 1e-9
    if not feas.any():
        raise RuntimeError(f"no feasible design in {branch_dir}")
    i = int(np.argmin(np.where(feas, info[COL[problem]].values, np.inf)))
    cand = {k: float(P[k][i]) for k in INPUT_COLS_V2}
    return cand, {k: float(info[k][i]) for k in INFO_COLS if k in info.columns}


def evaluate(cand, kk):
    avl = {k: float(v) for k, v in zip(INFO_COLS, evaluate_candidate(dict(cand), backend, kk)[:len(INFO_COLS)])}
    mzd = pitch_damping_omegaz(dict(cand), avl["center_mass"])
    a = lambda v: np.array([float(v)])
    psi = float(ev.pen_components(a(abs(avl["mz"])), a(avl["mx_beta"]), a(avl["my_beta"]), a(avl["cy"]), a(avl["delta_bal"]),
                                  a(avl["alpha_bal"]), a(avl["A"]), 0.001, 0.6, -5.0, 5.0, -10.0, 10.0, 0.5, 1.2, a(mzd))[0][0])
    return avl, float(mzd), psi


def job(idx, item):
    col = COL[item["problem"]]
    cand = dict(item["cand"])
    row = dict(key=item["key"], problem=item["problem"], branch=item["branch"], mlp_pred=item["mlp_pred"])
    first = last = None
    for it in range(8):
        avl, mzd, psi = evaluate(cand, 9300000 + idx * 20 + it)
        last = (avl, mzd, psi, dict(cand))
        if first is None:
            first = last
        if psi <= 1e-6:
            break
        new = dict(cand)
        if avl["cy"] > 0.6 - 1e-4:
            new["p0"] = float(np.clip(cand["p0"] * 0.5985 / avl["cy"], 5.0, 110.0))
        if mzd > -20.05 or avl["A"] < 0.501 or avl["my_beta"] > 0 or avl["mx_beta"] > 0:
            new["margin"] = float(np.clip(cand["margin"] - 0.01, -0.30, -0.05))
        if new == cand:
            break
        cand = new
    row["iterations"] = it + 1
    for tag, (avl, mzd, psi, c) in (("rt", first), ("fin", last)):
        row.update({f"{tag}_{k}": v for k, v in avl.items()})
        row.update({f"{tag}_mz_omegaz": mzd, f"{tag}_psi": psi, f"{tag}_p0": c["p0"], f"{tag}_margin": c["margin"],
                    f"{tag}_S_ref": avl[COL["mtow"]] / c["p0"]})
    row.update({"obj_retrim": row[f"rt_{col}"], "obj_final": row[f"fin_{col}"]})
    row.update({f"in_{k}": v for k, v in item["cand"].items()})
    return row


def job_retry(idx, item):
    """AVL occasionally returns without writing its output file: repeat the whole design, at most 3 attempts."""
    for attempt in range(3):
        try:
            return job(idx, item)
        except Exception as e:
            if attempt == 2:
                raise
            print(f"retry {item['key']} (attempt {attempt + 1} failed: {e!r})", flush=True)
            time.sleep(5)


def recheck(items, out_csv, workers=12):
    out_csv = Path(out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out_csv) if out_csv.is_file() else pd.DataFrame()
    have = set(done["key"]) if len(done) else set()
    rows = done.to_dict("records")
    todo = [(i, it) for i, it in enumerate(items) if it["key"] not in have]
    print(f"AVL re-evaluation: {len(todo)} designs to do ({len(have)} already done)", flush=True)
    errors = []
    t0 = time.time()
    with ThreadPoolExecutor(workers) as ex:
        fut = {ex.submit(job_retry, i, it): it for i, it in todo}
        for n, f in enumerate(as_completed(fut), 1):
            try:
                rows.append(f.result())
                pd.DataFrame(rows).to_csv(out_csv, index=False)
            except Exception as e:
                errors.append((fut[f]["key"], repr(e)))
                print("ERROR", fut[f]["key"], repr(e), flush=True)
                traceback.print_exception(type(e), e, e.__traceback__, file=sys.stdout)
            if n % 12 == 0 or n == len(todo):
                print(f"  {n}/{len(todo)} done, {time.time() - t0:.0f} s", flush=True)
    print(f"single AVL calls repeated: {RetryAvlBackend.retries}", flush=True)
    return pd.DataFrame(rows), errors
