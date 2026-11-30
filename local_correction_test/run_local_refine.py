"""Local AVL optimisation around the best surrogate design of every case (24 cases: 2 problems x 12 branches), resumable.

Usage:  python run_local_refine.py [--part 1|2|3] [--smoke]
  --part k   runs every third case (k=1,2,3) so that three machines can share the work; without it all 24 cases run in order.
  --smoke    one case, 2 generations (results in gen_local_smoke).
Each case: SHADE with the AVL backend, population 60 (init_local_<problem>: surrogate best, its repaired version when available,
and perturbations of 3 % and 8 % of the variable ranges), at most SHADE_MAX_GENERATIONS generations (default 60), seed OPT_SEED (default 20261112).
Finished cases are skipped; an interrupted case resumes from its checkpoint. A failing case stops the script (no automatic retry).
Log: local_refine_log[_part<k>].csv (seconds per case).
"""
import argparse, csv, os, subprocess, sys, time
from pathlib import Path
ROOT = Path(__file__).resolve().parent
BR = ["normal_1_1", "normal_1_2", "normal_1_3", "normal_2_1", "normal_2_2", "normal_2_3",
      "normal_3_1", "normal_3_2", "normal_3_3", "duck_1_x", "duck_2_x", "duck_3_x"]
ap = argparse.ArgumentParser(); ap.add_argument("--part", type=int, choices=(1, 2, 3)); ap.add_argument("--smoke", action="store_true")
a = ap.parse_args()
jobs = [(o, b) for o in ("mtow", "qt") for b in BR]
if a.smoke:
    jobs = [("mtow", "normal_2_2")]
elif a.part:
    jobs = [j for i, j in enumerate(jobs) if i % 3 == a.part - 1]
cap = "2" if a.smoke else os.environ.get("SHADE_MAX_GENERATIONS", "60")
seed = os.environ.get("OPT_SEED", "20261112")
log = ROOT / ("local_refine_log" + (f"_part{a.part}" if a.part else "") + ".csv")
print(f"{len(jobs)} cases, at most {cap} generations each", flush=True)
for n, (obj, b) in enumerate(jobs, 1):
    out = ROOT / ("gen_local_smoke" if a.smoke else f"gen_local_{obj}")
    if (out / b / "branch_done.json").exists():
        print(f"[{n}/{len(jobs)}] {obj} {b} done, skipped", flush=True); continue
    env = dict(os.environ, NO_PAUSE="1", ONLY_BRANCHES=b, BRANCH_INIT_DIR=f"init_local_{obj}", BRANCH_N_PER_BRANCH="60",
               SHADE_MAX_GENERATIONS=cap, OUTDIR=str(out), OPT_SEED=seed, OPT_CORES=os.environ.get("OPT_CORES", "12"), PYTHON_EXE=sys.executable)
    t0 = time.time(); st = time.strftime("%Y-%m-%d %H:%M:%S")
    r = subprocess.run(["cmd", "/c", str(ROOT / f"run_avl_{obj}.bat")], cwd=ROOT, env=env)
    ok = (out / b / "branch_done.json").exists()
    new = not log.exists()
    with log.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new: w.writerow(["problem", "branch", "started", "ended", "seconds", "status"])
        w.writerow([obj, b, st, time.strftime("%Y-%m-%d %H:%M:%S"), round(time.time() - t0, 1), "ok" if ok else f"FAILED rc={r.returncode}"])
    print(f"[{n}/{len(jobs)}] {obj} {b} {'ok' if ok else 'FAILED'} {time.time()-t0:.0f} s", flush=True)
    if not ok: sys.exit(1)
print("ALL DONE")
