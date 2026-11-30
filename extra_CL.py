"""Extra surrogate (MLP) runs: lift-coefficient limit applied to the required CL, and equal-evaluation stopping. 12 threads, resumable.

  CLreq_mtow          take-off-weight problem, CL <= 0.6 also applied to the required lift coefficient (9.81*p0/q), other constraints unchanged
  CLreq_margin_mtow   as above, plus a margin on the sideslip derivatives (<= -0.0005) and on the pitch damping (<= -21)
  EQEVAL_mtow/qt      original constraints, spread stop off, every branch stops after the number of evaluations of the AVL campaign
                      (avl_evaluations.json); the population-size schedule keeps the reference budget of 18000 evaluations

Same problem definition, seed (20261112) and initial populations (init_mtow, init_h500) as the AVL and MLP campaigns.
Usage:  python extra_CL.py            (everything; call again after an interruption)
        python extra_CL.py --smoke    (one branch, 2 generations; results in extra_CL_results_smoke)
Results: extra_CL_results\\<run>_s20261112\\<branch>\\ ; log: extra_CL_log.csv
"""
import csv, json, os, subprocess, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BR = ["normal_1_1", "normal_1_2", "normal_1_3", "normal_2_1", "normal_2_2", "normal_2_3",
      "normal_3_1", "normal_3_2", "normal_3_3", "duck_1_x", "duck_2_x", "duck_3_x"]
RUNS = {
    "CLreq_mtow": dict(obj="mtow", env={"NEW20_CL_ON_REQUIRED": "1"}),
    "CLreq_margin_mtow": dict(obj="mtow", env={"NEW20_CL_ON_REQUIRED": "1", "NEW20_BETA_MARGIN": "0.0005", "NEW20_MIN_MZ_OMEGAZ": "-21"}),
    "EQEVAL_mtow": dict(obj="mtow", env={"NEW20_ENABLE_SPREAD_STOP": "0"}, stop_evals=True),
    "EQEVAL_qt": dict(obj="qt", env={"NEW20_ENABLE_SPREAD_STOP": "0"}, stop_evals=True),
}


def run_one(run, branch, outroot):
    spec = RUNS[run]; obj = spec["obj"]
    os.chdir(HERE)
    env = {"NEW20_BACKEND": "mlp", "NEW20_MISSION_L_KM": "3000", "NEW20_MAX_CY": "0.6", "NEW20_FIXEDPOINT": "0", "NEW20_PENALIZE_MZ": "1",
           "NEW20_BIAS_MZ": "0.001", "NEW20_ENABLE_M0_FEEDBACK": "1", "NEW20_M0_SYNC_RELAX": "0.5", "NEW20_ENABLE_SPREAD_STOP": "1",
           "NEW20_SPREAD_STOP_MIN_FEASIBLE_RATIO": "0.1", "NEW20_PENALIZE_MZ_OMEGAZ": "1", "NEW20_MIN_MZ_OMEGAZ": "-20", "BRANCH_EPSILON": "0.0031",
           "NEW20_MLP_BATCH": "1", "NEW20_POPULATION_BATCH": "1", "OPT_SEED": "20261112", "TF_ENABLE_ONEDNN_OPTS": "0",
           "NEW20_MODEL_DIR_NORMAL": "models/aero_mlp_normal_merged_500k", "NEW20_MODEL_DIR_DUCK": "models/aero_mlp_duck_merged_500k",
           "NEW20_FIXED_H": "500" if obj == "qt" else "", "NEW20_OBJECTIVE": "mtow_out" if obj == "mtow" else "q_g_per_ton_km"}
    env.update(spec["env"])
    if spec.get("stop_evals"):
        env["SHADE_STOP_EVALS"] = str(json.load(open(HERE / "avl_evaluations.json"))[obj][branch])
    for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(k, os.environ.get(k, "12"))
    env["ONLY_BRANCHES"] = branch
    os.environ.update(env)
    sys.path.insert(0, str(HERE / "src")); sys.path.insert(0, str(HERE / "avl_optimize_portable" / "src_avl_full"))
    import runpy
    sys.argv = ["run_12branches_new20.py", "--backend", "mlp", "--outdir", str(outroot / f"{run}_s20261112"), "--model-dir", "models/aero_mlp_normal_merged_500k",
                "--cores", "12", "--init-dir", "init_mtow" if obj == "mtow" else "init_h500", "--n-per-branch", "140"]
    runpy.run_path(str(HERE / "src" / "run_12branches_new20.py"), run_name="__main__")


def log(row):
    p = HERE / "extra_CL_log.csv"
    new = not p.exists()
    with p.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["run", "started", "ended", "seconds", "status"])
        w.writerow(row)


def main():
    smoke = "--smoke" in sys.argv
    outroot = HERE / ("extra_CL_results_smoke" if smoke else "extra_CL_results")
    runs = ["CLreq_mtow"] if smoke else list(RUNS)
    branches = ["normal_2_2"] if smoke else BR
    for run in runs:
        for b in branches:
            if (outroot / f"{run}_s20261112" / b / "branch_done.json").exists():
                continue
            env = dict(os.environ)
            if smoke:
                env["SHADE_MAX_GENERATIONS"] = "2"
            t0 = time.time(); started = time.strftime("%Y-%m-%d %H:%M:%S")
            r = subprocess.run([sys.executable, str(HERE / "extra_CL.py"), "one", run, b, str(outroot)], cwd=HERE, env=env)
            ok = (outroot / f"{run}_s20261112" / b / "branch_done.json").exists()
            log([f"{run} {b}", started, time.strftime("%Y-%m-%d %H:%M:%S"), round(time.time() - t0, 1), "ok" if ok else f"FAILED rc={r.returncode}"])
            print(run, b, "ok" if ok else "FAILED", "%.0f s" % (time.time() - t0), flush=True)
            if not ok:
                return 1
    print("ALL DONE", flush=True)
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "one":
        run_one(sys.argv[2], sys.argv[3], Path(sys.argv[4]))
    else:
        sys.exit(main())
