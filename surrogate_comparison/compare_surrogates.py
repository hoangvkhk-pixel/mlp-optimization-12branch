"""Comparison of surrogate types on the conventional-family aerodynamic database (180,000 training / 22,500 test samples):
   MLP (paper architecture), ResNet-type network, Gaussian process (Kriging, Matern-5/2 ARD, shared kernel).
Same inputs/outputs, same standardization (training-set scalers of the paper), same test set. Neural networks: same recipe and loss weights."""
import json, os, sys, time
import numpy as np
import joblib
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel as C, Matern, WhiteKernel

BASE = "D:/OptimizationNewMLP/opt_rerun_20261112/mlp_opt_portable_20261112"
PREP = f"{BASE}/merged_train/merged_train/prepared_normal"
MD = f"{BASE}/mlp_opt_allcases_portable_20261113/models/aero_mlp_normal_macfix_300k"
OUT = "D:/OptimizationNewMLP/opt_rerun_20261112/analysis_surrogate_comparison_20261120"
os.makedirs(OUT, exist_ok=True)
OUTC = ["cx", "cy", "mz_ref", "mx_beta", "my_beta", "K"]
W = np.array([3, 1, 1, 1, 1, 2], dtype="float32")

Xtr = np.load(f"{PREP}/train_X.npy").astype("float64"); Ytr = np.load(f"{PREP}/train_Y.npy").astype("float64")
Xte = np.load(f"{PREP}/test_X.npy").astype("float64"); Yte = np.load(f"{PREP}/test_Y.npy").astype("float64")
sx, sy = joblib.load(f"{MD}/scaler_X.joblib"), joblib.load(f"{MD}/scaler_Y.joblib")
Xtr_s, Xte_s = sx.transform(Xtr), sx.transform(Xte)
Ytr_s = sy.transform(Ytr)
rng = np.random.default_rng(20261120)
perm = rng.permutation(len(Xtr))


def metrics(pred_s):
    pred = sy.inverse_transform(pred_s)
    mae = np.abs(pred - Yte).mean(0)
    r2 = 1 - ((pred - Yte) ** 2).sum(0) / ((Yte - Yte.mean(0)) ** 2).sum(0)
    return mae, r2


rows = []


def record(name, n, fit_s, pred_s_time, pred_s, params):
    mae, r2 = metrics(pred_s)
    row = dict(model=name, n_train=n, fit_seconds=round(fit_s, 1), predict_ms_per_1000=round(1000 * pred_s_time / len(Xte_s) * 1000, 3), params=params)
    for j, o in enumerate(OUTC):
        row["mae_" + o] = float(mae[j]); row["r2_" + o] = float(r2[j])
    rows.append(row)
    json.dump(rows, open(f"{OUT}/comparison_results_{os.environ.get('CMP_TAG', 'all')}.json", "w"), indent=1)
    print(name, n, "fit %.0fs" % fit_s, "MAE cx %.5f cy %.5f K %.3f" % (mae[0], mae[1], mae[5]), "R2 K %.4f" % r2[5], flush=True)


# ------------------------------------------------------------------ neural networks
def build(kind):
    from tensorflow import keras
    from tensorflow.keras import layers
    inp = keras.Input((20,))
    if kind == "MLP":
        x = inp
        for u in (512, 256, 128, 64):
            x = layers.Dense(u)(x); x = layers.Activation("silu")(x); x = layers.BatchNormalization()(x); x = layers.Dropout(0.03)(x)
    else:  # ResNet-type: input projection, 4 residual blocks of width 256
        x = layers.Dense(256)(inp)
        for _ in range(4):
            h = layers.Dense(256)(x); h = layers.BatchNormalization()(h); h = layers.Activation("silu")(h); h = layers.Dropout(0.03)(h)
            h = layers.Dense(256)(h); h = layers.BatchNormalization()(h)
            x = layers.Activation("silu")(layers.Add()([x, h]))
    out = layers.Dense(6)(x)
    m = keras.Model(inp, out)
    m.compile(optimizer=keras.optimizers.Adam(1e-3), loss=lambda y, p: keras.ops.mean(keras.ops.square(y - p) * W))
    return m


def run_nn(kind, n, max_epochs):
    from tensorflow import keras
    keras.utils.set_random_seed(42)
    idx = perm[:n]
    m = build(kind)
    cb = [keras.callbacks.EarlyStopping(patience=30, restore_best_weights=True), keras.callbacks.ReduceLROnPlateau(factor=0.5, patience=12, min_lr=1e-6)]
    t = time.time()
    h = m.fit(Xtr_s[idx].astype("float32"), Ytr_s[idx].astype("float32"), batch_size=min(512, max(32, n // 8)), epochs=max_epochs, validation_split=0.1, callbacks=cb, verbose=0)
    fit = time.time() - t
    m.predict(Xte_s[:256].astype("float32"), verbose=0)
    t = time.time()
    p = m.predict(Xte_s.astype("float32"), batch_size=4096, verbose=0)
    pt = time.time() - t
    record(f"{kind}", n, fit, pt, p.astype("float64"), int(m.count_params()))
    print("   epochs", len(h.history["loss"]), flush=True)


# ------------------------------------------------------------------ Kriging
def run_gp(n):
    idx = perm[:n]
    kern = C(1.0, (1e-2, 1e2)) * Matern(length_scale=np.ones(20), length_scale_bounds=(1e-2, 1e3), nu=2.5) + WhiteKernel(1e-3, (1e-8, 1e-1))
    gp = GaussianProcessRegressor(kernel=kern, normalize_y=False, n_restarts_optimizer=0, random_state=0)
    t = time.time(); gp.fit(Xtr_s[idx], Ytr_s[idx]); fit = time.time() - t
    t = time.time(); p = gp.predict(Xte_s); pt = time.time() - t
    record("Kriging (GP, Matern-5/2 ARD)", n, fit, pt, p, int(gp.kernel_.n_dims) if hasattr(gp.kernel_, "n_dims") else 22)


if __name__ == "__main__":
    which = sys.argv[1:] or ["all"]
    if "gp" in which or "all" in which:
        for n in (1000, 2000, 3000):
            run_gp(n)
    if "nn" in which or "all" in which:
        kinds = os.environ.get("NN_KINDS", "MLP,ResNet").split(",")
        sizes = [int(x) for x in os.environ.get("NN_SIZES", "1000,3000,20000,180000").split(",")]
        epochs = {1000: 300, 3000: 300, 20000: 250, 180000: 120}
        for kind in kinds:
            for n in sizes:
                run_nn(kind, n, epochs[n])
    print("DONE", flush=True)
