"""Extra surrogate (MLP) runs, 12 threads, resumable.

  B  surrogate optimisation with the same number of generations per branch as the AVL campaign (seed 20261112, same initial population),
     both problems (24 short runs);
  D  sensitivity to the drag model: predicted cx multiplied by 0.9 and 1.1 (K divided by the same factor), both problems (4 runs of 12 branches).

Usage:  python extra_AD.py            (everything; call again after an interruption)
        python extra_AD.py --smoke    (tiny test: one branch, 2 generations)
        python extra_AD.py run_D <mtow|qt> <factor>   (single D run, used internally)
Results: extra_AD_results\\B_eqbudget_<problem>_s20261112\\<branch>\\ and extra_AD_results\\D_cx<factor>_<problem>\\<branch>\\ ; log: extra_AD_log.csv
"""
import csv, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BR = ["normal_1_1", "normal_1_2", "normal_1_3", "normal_2_1", "normal_2_2", "normal_2_3",
      "normal_3_1", "normal_3_2", "normal_3_3", "duck_1_x", "duck_2_x", "duck_3_x"]


def run_D_single(obj, f, outdir):
    os.chdir(HERE)
    env = {"NEW20_BACKEND": "mlp", "NEW20_MISSION_L_KM": "3000", "NEW20_MAX_CY": "0.6", "NEW20_FIXEDPOINT": "0", "NEW20_PENALIZE_MZ": "1",
           "NEW20_BIAS_MZ": "0.001", "NEW20_ENABLE_M0_FEEDBACK": "1", "NEW20_M0_SYNC_RELAX": "0.5", "NEW20_ENABLE_SPREAD_STOP": "1",
           "NEW20_SPREAD_STOP_MIN_FEASIBLE_RATIO": "0.1", "NEW20_PENALIZE_MZ_OMEGAZ": "1", "NEW20_MIN_MZ_OMEGAZ": "-20", "BRANCH_EPSILON": "0.0031",
           "NEW20_MLP_BATCH": "1", "NEW20_POPULATION_BATCH": "1", "OPT_SEED": "20261112", "TF_ENABLE_ONEDNN_OPTS": "0",
           "NEW20_MODEL_DIR_NORMAL": "models/aero_mlp_normal_merged_500k", "NEW20_MODEL_DIR_DUCK": "models/aero_mlp_duck_merged_500k",
           "NEW20_FIXED_H": "500" if obj == "qt" else "", "NEW20_OBJECTIVE": "mtow_out" if obj == "mtow" else "q_g_per_ton_km"}
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(k, os.environ.get(k, "12"))
    os.environ.update(env)
    sys.path.insert(0, str(HERE / "src")); sys.path.insert(0, str(HERE / "avl_optimize_portable" / "src_avl_full"))
    import numpy as np
    import population_batch_evaluation as pbe

    class Proxy:
        def __init__(self, sy, fac):
            self._sy, self._f = sy, fac

        def inverse_transform(self, x):
            y = np.array(self._sy.inverse_transform(x), dtype=float)
            y[:, 0] *= self._f   # cx
            y[:, 5] /= self._f   # K
            return y

        def __getattr__(self, n):
            return getattr(self._sy, n)

    orig = pbe.PopulationBatchEvaluator.__init__

    def patched(self, *a, **k):
        orig(self, *a, **k)
        for m in self.models.values():
            m.sy = Proxy(m.sy, f)
    pbe.PopulationBatchEvaluator.__init__ = patched
    import runpy
    sys.argv = ["run_12branches_new20.py", "--backend", "mlp", "--outdir", str(outdir), "--model-dir", "models/aero_mlp_normal_merged_500k",
                "--cores", "12", "--init-dir", "init_mtow" if obj == "mtow" else "init_h500", "--n-per-branch", "140"]
    runpy.run_path(str(HERE / "src" / "run_12branches_new20.py"), run_name="__main__")


def log(row):
    p = HERE / "extra_AD_log.csv"
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run", "started", "ended", "seconds", "status"])
        w.writerow(row)


def main():
    smoke = "--smoke" in sys.argv
    res = HERE / ("extra_AD_results_smoke" if smoke else "extra_AD_results")
    caps = json.load(open(HERE / "avl_generations.json"))
    branches = ["normal_2_2"] if smoke else BR
    # ---- B
    for obj, bat in (("mtow", "run_mlp_mtow.bat"), ("qt", "run_mlp_qt.bat")):
        outdir = res / f"B_eqbudget_{obj}_s20261112"
        for b in branches:
            if (outdir / b / "branch_done.json").exists():
                continue
            env = dict(os.environ, NO_PAUSE="1", ONLY_BRANCHES=b, SHADE_MAX_GENERATIONS=str(2 if smoke else caps[obj][b]), OUTDIR=str(outdir),
                       OPT_SEED="20261112", OPT_CORES="12", PYTHON_EXE=sys.executable, TF_ENABLE_ONEDNN_OPTS="0")
            t0 = time.time(); started = time.strftime("%Y-%m-%d %H:%M:%S")
            r = subprocess.run(["cmd", "/c", str(HERE / bat)], cwd=HERE, env=env)
            ok = (outdir / b / "branch_done.json").exists()
            log([f"B {obj} {b} cap {2 if smoke else caps[obj][b]}", started, time.strftime("%Y-%m-%d %H:%M:%S"), round(time.time() - t0, 1), "ok" if ok else f"FAILED rc={r.returncode}"])
            print("B", obj, b, "ok" if ok else "FAILED", "%.0f s" % (time.time() - t0), flush=True)
            if not ok:
                return 1
    # ---- D
    for obj in ("mtow", "qt"):
        for fac in (0.9, 1.1):
            outdir = res / f"D_cx{fac}_{obj}"
            need = branches
            if all((outdir / b / "branch_done.json").exists() for b in need):
                continue
            env = dict(os.environ)
            if smoke:
                env.update(ONLY_BRANCHES="normal_2_2", SHADE_MAX_GENERATIONS="2")
            t0 = time.time(); started = time.strftime("%Y-%m-%d %H:%M:%S")
            r = subprocess.run([sys.executable, str(HERE / "extra_AD.py"), "run_D", obj, str(fac), str(outdir)], cwd=HERE, env=env)
            ok = all((outdir / b / "branch_done.json").exists() for b in need)
            log([f"D {obj} cx x{fac}", started, time.strftime("%Y-%m-%d %H:%M:%S"), round(time.time() - t0, 1), "ok" if ok else f"FAILED rc={r.returncode}"])
            print("D", obj, fac, "ok" if ok else "FAILED", "%.0f s" % (time.time() - t0), flush=True)
            if not ok:
                return 1
        if smoke:
            break
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "run_D":
        run_D_single(sys.argv[2], float(sys.argv[3]), sys.argv[4])
    else:
        sys.exit(main())
