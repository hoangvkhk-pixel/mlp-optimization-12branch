# original12 optimisation - MLP surrogate (500k)

MLP-surrogate optimisation of the 12 original12 aircraft branches for both problems: minimum take-off weight (H free, 500..10000 m) and minimum fuel per ton-km (H fixed at 500 m). The trained normal and duck models are in `models/`.

## Contents

| Folder or file | Content |
|---|---|
| `src/`, `avl_optimize_portable/` | optimisation, sizing and AVL wrapper sources |
| `init_*` | initial populations |
| `run_mlp_mtow.bat`, `run_mlp_qt.bat`, `run_all_cases.py` | optimisation runs |
| `results/seeds/` | eleven seeds for each problem (seeds 20261112..20261122) |
| `results/same_budget_and_drag/` | equal-generation runs and drag-model sensitivity (`extra_AD.py`) |
| `results/equal_evaluations_and_required_CL/` | equal-evaluation runs and the run with the limit on the required CL (`extra_CL.py`) |
| `results/avl_recheck.csv` | AVL re-evaluation of the best designs (`avl_recheck.py`) |
| `analysis/` | result tables and the range-extrapolation script |
| `surrogate_comparison/` | comparison of the MLP with ResNet and Kriging on the 300,000-sample Latin-hypercube database |
| `local_correction_test/` | AVL local-correction test and its summaries; it uses the 300k models (branch `main`) |

For each branch the results keep the initial population, the files of the last generation, the per-generation timing log and the summaries.

## Running

The packaged runs: `python run_all_cases.py --groups paired multi`. A 64-bit Python with numpy, pandas, scipy, joblib, openpyxl, scikit-learn and tensorflow is required (greenlet for population batching). Analysis, comparison and test scripts contain the folder paths of the computer they were run on; adjust them before use.

The models and the training database are in the models repository, branch `paper-500k`.
