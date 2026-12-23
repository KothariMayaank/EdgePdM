"""
Edge-AI Predictive Maintenance experiment on the AI4I 2020 dataset.

Compares cloud-style baselines (Decision Tree, Random Forest, SVM, MLP on raw
sensor features) with the proposed EdgePdM model: physics-informed features +
compact gradient-boosted trees + validation-tuned decision threshold.
Also exports tree models to C, compiles them and measures per-sample latency,
and runs an analytical edge-vs-cloud latency / traffic simulation.
"""
import json, os, subprocess, sys, time, textwrap
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, average_precision_score,
                             confusion_matrix, precision_recall_curve)

DATA = sys.argv[1]
OUT = sys.argv[2]
os.makedirs(OUT, exist_ok=True)
SEED = 42

df = pd.read_csv(DATA, encoding="utf-8-sig")
df.columns = ["UDI", "PID", "Type", "Tair", "Tproc", "RPM", "Torque", "Wear",
              "y", "TWF", "HDF", "PWF", "OSF", "RNF"]
df["TypeCode"] = df["Type"].map({"L": 0, "M": 1, "H": 2})
y = df["y"].values

RAW = ["TypeCode", "Tair", "Tproc", "RPM", "Torque", "Wear"]

def physics_features(d):
    """Cheap features computable on a microcontroller from raw readings."""
    f = d[RAW].copy()
    f["dT"] = d["Tproc"] - d["Tair"]                       # heat-dissipation margin [K]
    f["Power"] = d["Torque"] * d["RPM"] * 2 * np.pi / 60   # mechanical power [W]
    f["Strain"] = d["Wear"] * d["Torque"]                  # tool-wear x torque [min*Nm]
    return f

X_raw = df[RAW].values.astype(float)
X_pi = physics_features(df).values.astype(float)
PI_NAMES = list(physics_features(df).columns)

stats = {
    "n_samples": int(len(df)), "n_fail": int(y.sum()),
    "fail_rate": float(y.mean()),
    "modes": {m: int(df[m].sum()) for m in ["TWF", "HDF", "PWF", "OSF", "RNF"]},
}

# ---------------------------------------------------------------- models
def make_models():
    return {
        "DT (raw)": ("raw", lambda: DecisionTreeClassifier(max_depth=8, class_weight="balanced", random_state=SEED)),
        "RF (raw)": ("raw", lambda: RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=SEED)),
        "SVM-RBF (raw)": ("raw", lambda: make_pipeline(StandardScaler(), SVC(C=10, gamma="scale", class_weight="balanced", probability=True, random_state=SEED))),
        "MLP (raw)": ("raw", lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=600, early_stopping=True, random_state=SEED))),
        "GBDT (raw, t=0.5)": ("raw", lambda: GradientBoostingClassifier(n_estimators=60, max_depth=3, learning_rate=0.2, random_state=SEED)),
        "EdgePdM w/o tuning (t=0.5)": ("pi", lambda: GradientBoostingClassifier(n_estimators=60, max_depth=3, learning_rate=0.2, random_state=SEED)),
        "EdgePdM (proposed)": ("pi", lambda: GradientBoostingClassifier(n_estimators=60, max_depth=3, learning_rate=0.2, random_state=SEED)),
    }
TUNED = {"EdgePdM (proposed)"}

def tune_threshold(model, Xtr, ytr, make):
    """Pick threshold that maximises F1 on an inner validation split."""
    Xa, Xv, ya, yv = train_test_split(Xtr, ytr, test_size=0.25, stratify=ytr, random_state=SEED)
    m = make(); m.fit(Xa, ya)
    p = m.predict_proba(Xv)[:, 1]
    pr, rc, th = precision_recall_curve(yv, p)
    f1 = 2 * pr * rc / (pr + rc + 1e-12)
    return float(th[np.argmax(f1[:-1])])

skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
models = make_models()
rows = []
cm_total = {k: np.zeros((2, 2), int) for k in models}
oof = {k: np.zeros(len(y)) for k in models}
for name, (feat, make) in models.items():
    X = X_raw if feat == "raw" else X_pi
    for fold, (tr, te) in enumerate(skf.split(X, y)):
        m = make(); t0 = time.perf_counter(); m.fit(X[tr], y[tr]); ttrain = time.perf_counter() - t0
        p = m.predict_proba(X[te])[:, 1]
        thr = tune_threshold(m, X[tr], y[tr], make) if name in TUNED else 0.5
        yp = (p >= thr).astype(int)
        oof[name][te] = p
        cm_total[name] += confusion_matrix(y[te], yp, labels=[0, 1])
        rows.append(dict(model=name, fold=fold, thr=thr,
                         acc=accuracy_score(y[te], yp),
                         prec=precision_score(y[te], yp, zero_division=0),
                         rec=recall_score(y[te], yp),
                         f1=f1_score(y[te], yp),
                         auc=roc_auc_score(y[te], p),
                         ap=average_precision_score(y[te], p),
                         train_s=ttrain))
    print(name, "done", flush=True)

res = pd.DataFrame(rows)
summary = res.groupby("model", sort=False).agg(["mean", "std"])
summary.to_csv(f"{OUT}/cv_results.csv")
print(summary[[("acc", "mean"), ("prec", "mean"), ("rec", "mean"), ("f1", "mean"), ("f1", "std"), ("auc", "mean"), ("ap", "mean")]].round(4))

# ------------------------------------------- final models on full data (for size / latency)
final = {}
for name, (feat, make) in models.items():
    X = X_raw if feat == "raw" else X_pi
    m = make(); m.fit(X, y); final[name] = (m, feat)

def tree_nodes(est):
    return est.tree_.node_count

def model_size_bytes(m):
    """Deployed size estimate: tree node = 12 B (int16 feat, float32 thr, 2x int16 child, float32 leaf value share);
    NN/SVM params as float32 (4 B)."""
    if isinstance(m, DecisionTreeClassifier):
        return tree_nodes(m) * 12, tree_nodes(m)
    if isinstance(m, RandomForestClassifier):
        n = sum(tree_nodes(e) for e in m.estimators_); return n * 12, n
    if isinstance(m, GradientBoostingClassifier):
        n = sum(tree_nodes(e) for e in m.estimators_.ravel()); return n * 12, n
    clf = m[-1]
    if isinstance(clf, MLPClassifier):
        n = sum(w.size for w in clf.coefs_) + sum(b.size for b in clf.intercepts_); return n * 4, n
    if isinstance(clf, SVC):
        n = clf.support_vectors_.size + clf.dual_coef_.size; return n * 4, n
    return None, None

# ---------------------------------------------------------------- C export
def tree_to_c(tree, fname, value_fn):
    t = tree.tree_
    lines = [f"static float {fname}(const float *x) {{"]
    def rec(node, ind):
        pad = "  " * ind
        if t.children_left[node] == -1:
            lines.append(f"{pad}return {value_fn(t.value[node]):.9e}f;")
        else:
            lines.append(f"{pad}if (x[{t.feature[node]}] <= {t.threshold[node]:.9e}f) {{")
            rec(t.children_left[node], ind + 1)
            lines.append(f"{pad}}} else {{")
            rec(t.children_right[node], ind + 1)
            lines.append(f"{pad}}}")
    rec(0, 1); lines.append("}")
    return "\n".join(lines)

def export_c(name, m):
    parts, body = [], []
    if isinstance(m, GradientBoostingClassifier):
        init = float(np.log(m.init_.class_prior_[1] / m.init_.class_prior_[0]))
        for i, e in enumerate(m.estimators_[:, 0]):
            parts.append(tree_to_c(e, f"t{i}", lambda v: float(v.ravel()[0])))
        body.append(f"  float s = {init:.9e}f;")
        body += [f"  s += {m.learning_rate:.9e}f * t{i}(x);" for i in range(len(m.estimators_))]
        body.append("  return 1.0f / (1.0f + expf(-s));")
    elif isinstance(m, RandomForestClassifier):
        for i, e in enumerate(m.estimators_):
            parts.append(tree_to_c(e, f"t{i}", lambda v: float(v.ravel()[1] / v.ravel().sum())))
        body.append("  float s = 0;")
        body += [f"  s += t{i}(x);" for i in range(len(m.estimators_))]
        body.append(f"  return s / {len(m.estimators_)}.0f;")
    elif isinstance(m, DecisionTreeClassifier):
        parts.append(tree_to_c(m, "t0", lambda v: float(v.ravel()[1] / v.ravel().sum())))
        body.append("  return t0(x);")
    else:
        return None
    nfeat = m.n_features_in_
    src = "#include <math.h>\n#include <stdio.h>\n#include <stdlib.h>\n#include <time.h>\n" + "\n".join(parts)
    src += "\nfloat predict(const float *x) {\n" + "\n".join(body) + "\n}\n"
    src += textwrap.dedent(f"""
    int main(int argc, char **argv) {{
      int n; float *X; FILE *f = fopen(argv[1], "rb");
      fread(&n, 4, 1, f); X = malloc(sizeof(float) * n * {nfeat}); fread(X, 4, n * {nfeat}, f); fclose(f);
      FILE *o = fopen(argv[2], "w"); volatile float acc = 0;
      for (int i = 0; i < n; i++) fprintf(o, "%.6f\\n", predict(X + i * {nfeat}));
      fclose(o);
      struct timespec a, b; int R = 50;
      clock_gettime(CLOCK_MONOTONIC, &a);
      for (int r = 0; r < R; r++) for (int i = 0; i < n; i++) acc += predict(X + i * {nfeat});
      clock_gettime(CLOCK_MONOTONIC, &b);
      double ns = ((b.tv_sec - a.tv_sec) * 1e9 + (b.tv_nsec - a.tv_nsec)) / ((double)R * n);
      printf("%.2f\\n", ns); return 0;
    }}
    """)
    safe = "".join(c if c.isalnum() else "_" for c in name)
    cpath = f"{OUT}/c/{safe}.c"; os.makedirs(f"{OUT}/c", exist_ok=True)
    open(cpath, "w").write(src)
    binp = cpath[:-2]
    subprocess.run(["gcc", "-O2", "-w", "-o", binp, cpath, "-lm"], check=True)
    return binp

Xtest_raw = X_raw[:2000].astype(np.float32); Xtest_pi = X_pi[:2000].astype(np.float32)
deploy = []
for name, (m, feat) in final.items():
    size_b, nparams = model_size_bytes(m)
    Xs = Xtest_raw if feat == "raw" else Xtest_pi
    # python batch-1 latency
    t0 = time.perf_counter()
    for i in range(200): m.predict_proba(Xs[i:i + 1])
    py_ms = (time.perf_counter() - t0) / 200 * 1e3
    c_ns, c_ok = None, None
    binp = export_c(name, m)
    if binp:
        fbin = f"{OUT}/c/x_{feat}.bin"
        with open(fbin, "wb") as fh:
            fh.write(np.int32(len(Xs)).tobytes()); fh.write(Xs.tobytes())
        out = subprocess.run([binp, fbin, f"{OUT}/c/pred.txt"], capture_output=True, text=True, check=True)
        c_ns = float(out.stdout.strip())
        cp = np.loadtxt(f"{OUT}/c/pred.txt")
        c_ok = float(np.max(np.abs(cp - m.predict_proba(Xs.astype(float))[:, 1])))
    deploy.append(dict(model=name, params_or_nodes=nparams, size_kB=size_b / 1024 if size_b else None,
                       py_batch1_ms=py_ms, c_ns_per_sample=c_ns, c_max_abs_err=c_ok))
dep = pd.DataFrame(deploy); dep.to_csv(f"{OUT}/deploy.csv", index=False)
print(dep.round(4))

# ------------------------------------- edge vs cloud latency / traffic simulation
# Assumptions (stated in report): 1 Hz sampling per machine, 100 machines,
# raw MQTT message 64 B (6 float32 + topic/header), alert message 96 B,
# heartbeat summary 128 B every 60 s, WAN RTT ~ lognormal(mean ~80 ms), LAN hop 2 ms.
rng = np.random.default_rng(SEED)
N_MACH, HOURS = 100, 24
samples = N_MACH * 3600 * HOURS
thr_prop = res[res.model == "EdgePdM (proposed)"].thr.mean()
alert_rate = float(((oof["EdgePdM (proposed)"] >= thr_prop)).mean())
cloud_bytes = samples * 64
edge_bytes = samples * alert_rate * 96 + N_MACH * (3600 // 60) * HOURS * 128
c_inf_ms = dep.set_index("model").loc["EdgePdM (proposed)", "c_ns_per_sample"] / 1e6
rf_srv_ms = dep.set_index("model").loc["RF (raw)", "c_ns_per_sample"] / 1e6
mcu_factor = 60.0  # Cortex-M4F @ ~80-100 MHz vs desktop core, conservative slowdown
wan = rng.lognormal(mean=np.log(70), sigma=0.45, size=20000)
lat_cloud = 2 + wan + 5 + rf_srv_ms           # gateway hop + WAN RTT + broker/queue + RF inference
lat_edge = c_inf_ms * mcu_factor + 0.0        # on-device inference, alert raised locally
sim = dict(machines=N_MACH, hours=HOURS, alert_rate=alert_rate,
           cloud_MB_day=cloud_bytes / 1e6, edge_MB_day=edge_bytes / 1e6,
           traffic_reduction_pct=100 * (1 - edge_bytes / cloud_bytes),
           cloud_lat_mean_ms=float(lat_cloud.mean()), cloud_lat_p95_ms=float(np.percentile(lat_cloud, 95)),
           edge_lat_ms_est=float(lat_edge), mcu_factor=mcu_factor)
json.dump(dict(stats=stats, sim=sim, thr_mean=float(thr_prop)), open(f"{OUT}/sim.json", "w"), indent=2)
print(json.dumps(sim, indent=2))

# ---------------------------------------------------------------- figures
plt.rcParams.update({"font.size": 9, "font.family": "serif"})
order = list(models.keys())
mean = res.groupby("model").mean(numeric_only=True).loc[order]
std = res.groupby("model").std(numeric_only=True).loc[order]
short = ["DT", "RF", "SVM", "MLP", "GBDT", "Abl.", "Prop."]
fig, ax = plt.subplots(figsize=(3.5, 2.4))
xs = np.arange(len(order)); w = 0.27
for k, (met, lab, col) in enumerate([("prec", "Precision", "#9bb7d4"), ("rec", "Recall", "#4a7fb5"), ("f1", "F1-score", "#c0392b")]):
    ax.bar(xs + (k - 1) * w, mean[met], w, yerr=std[met], label=lab, color=col, capsize=1.5, error_kw={"lw": 0.6})
ax.set_xticks(xs); ax.set_xticklabels(short, fontsize=7.5); ax.set_ylim(0.3, 1.0)
ax.set_ylabel("Score (5-fold CV)"); ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
ax.grid(axis="y", lw=0.3); fig.tight_layout(); fig.savefig(f"{OUT}/fig_metrics.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.5, 2.3))
d2 = dep.set_index("model").loc[order]
for i, nm in enumerate(order):
    ax.scatter(d2.loc[nm, "size_kB"], mean.loc[nm, "f1"], s=28,
               color="#c0392b" if "proposed" in nm else "#4a7fb5", zorder=3)
    off = {"Abl.": (6, -9), "Prop.": (6, 2)}.get(short[i], (5, -3))
    ax.annotate(short[i], (d2.loc[nm, "size_kB"], mean.loc[nm, "f1"]),
                fontsize=7, xytext=off, textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("Deployed model size (kB, log)"); ax.set_ylabel("F1-score")
ax.grid(lw=0.3); fig.tight_layout(); fig.savefig(f"{OUT}/fig_size_f1.pdf"); plt.close(fig)

fig, ax = plt.subplots(figsize=(3.5, 2.0))
ax.hist(lat_cloud, bins=np.logspace(np.log10(20), np.log10(400), 50), color="#4a7fb5", alpha=0.85, label="Cloud-centric (RF)")
ax.axvline(lat_edge, color="#c0392b", lw=1.5, label=f"EdgePdM on-device (~{lat_edge*1000:.0f} µs)")
ax.set_xscale("log"); ax.set_xlabel("Decision latency (ms, log scale)"); ax.set_ylabel("Count")
ax.legend(fontsize=7, frameon=False, loc="upper left"); ax.set_xlim(1e-3, 1e3); fig.tight_layout(); fig.savefig(f"{OUT}/fig_latency.pdf"); plt.close(fig)

# feature importance of proposed
imp = pd.Series(final["EdgePdM (proposed)"][0].feature_importances_, index=PI_NAMES).sort_values()
fig, ax = plt.subplots(figsize=(3.5, 2.0))
imp.plot.barh(ax=ax, color=["#c0392b" if n in ("dT", "Power", "Strain") else "#4a7fb5" for n in imp.index])
ax.set_xlabel("Feature importance (EdgePdM)"); fig.tight_layout(); fig.savefig(f"{OUT}/fig_importance.pdf"); plt.close(fig)

json.dump({k: v.tolist() for k, v in cm_total.items()}, open(f"{OUT}/confusion.json", "w"))
print("CM proposed", cm_total["EdgePdM (proposed)"].tolist(), "CM RF", cm_total["RF (raw)"].tolist())
