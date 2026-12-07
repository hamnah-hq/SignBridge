"""Evaluate the trained models on the held-out test people and write everything to results/.

Outputs: metrics.json, summary.md, per-class reports (csv), confusion-matrix figures,
model comparison figure, leave-one-person-out table, RF feature importance, and a live-test summary.
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             precision_recall_fscore_support)
from sklearn.model_selection import train_test_split

from signbridge import config, features
from train import load_data

MODEL_NAMES = {"rf": "Random Forest", "mlp": "MLP"}


def macro_scores(y_true, y_pred):
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred), "precision_macro": p,
            "recall_macro": r, "f1_macro": f}


def plot_confusion(y_true, y_pred, labels, title, path):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels, ax=axes[0])
    axes[0].set_title(f"{title}: counts")
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    sns.heatmap(norm, annot=True, fmt=".2f", cmap="Blues", vmin=0, vmax=1,
                xticklabels=labels, yticklabels=labels, ax=axes[1])
    axes[1].set_title(f"{title}: per-sign fraction (recall)")
    for ax in axes:
        ax.set_xlabel("Predicted sign")
        ax.set_ylabel("True sign")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def latency_ms(model, X, n=200):
    X = X[: min(n, len(X))]
    start = time.perf_counter()
    for row in X:
        model.predict_proba(row.reshape(1, -1))
    return (time.perf_counter() - start) / len(X) * 1000


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_PATH))
    ap.add_argument("--models-dir", default=str(config.MODELS_DIR))
    ap.add_argument("--results-dir", default=str(config.RESULTS_DIR))
    args = ap.parse_args(argv)

    models_dir, out = Path(args.models_dir), Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((models_dir / "meta.json").read_text())
    df = load_data(args.data)
    X = df[features.FEATURE_NAMES].to_numpy(dtype=np.float32)
    y = df["sign"].to_numpy()
    persons = sorted(df["person"].unique())

    if meta["split_mode"] == "random_dev":
        print("*** WARNING: models were trained with --dev-random-split. Do NOT report these numbers.")
        test_mask = np.zeros(len(df), bool)
        test_mask[meta["test_row_idx"]] = True
    else:
        test_mask = df["person"].isin(meta["test_persons"]).to_numpy()
    labels = sorted(set(y))
    X_test, y_test = X[test_mask], y[test_mask]
    X_train, y_train = X[~test_mask], y[~test_mask]

    metrics, summary_rows = {"split_mode": meta["split_mode"], "test_persons": meta["test_persons"],
                             "n_train_rows": int((~test_mask).sum()), "n_test_rows": int(test_mask.sum())}, []
    loaded = {}
    for key, nice in MODEL_NAMES.items():
        path = models_dir / f"{key}.joblib"
        if not path.exists():
            continue
        model = joblib.load(path)
        loaded[key] = model
        pred = model.predict(X_test)
        m = macro_scores(y_test, pred)
        m["latency_ms_per_prediction"] = latency_ms(model, X_test)
        metrics[key] = m
        report = classification_report(y_test, pred, labels=labels, output_dict=True, zero_division=0)
        pd.DataFrame(report).T.round(3).to_csv(out / f"classification_report_{key}.csv")
        plot_confusion(y_test, pred, labels, f"{nice} (test people)", out / f"confusion_matrix_{key}.png")
        summary_rows.append({"model": nice, **{k: round(v, 3) for k, v in m.items()}})

    # --- model comparison figure ---
    if len(loaded) > 0:
        comp = pd.DataFrame(summary_rows).set_index("model")[["accuracy", "precision_macro", "recall_macro", "f1_macro"]]
        ax = comp.plot(kind="bar", figsize=(7, 4), ylim=(0, 1.05))
        ax.set_title("Model comparison on held-out test people")
        ax.set_ylabel("score")
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.savefig(out / "model_comparison.png", dpi=150)
        plt.close()

    # --- leave-one-person-out and the "optimistic" random split ---
    lopo_rows, random_rows = [], []
    if meta["split_mode"] == "by_person" and len(persons) >= 3:
        for key, model in loaded.items():
            for p in persons:
                m_test = (df["person"] == p).to_numpy()
                est = clone(model).fit(X[~m_test], y[~m_test])
                s = macro_scores(y[m_test], est.predict(X[m_test]))
                lopo_rows.append({"model": MODEL_NAMES[key], "left_out_person": p, **{k: round(v, 3) for k, v in s.items()}})
        lopo = pd.DataFrame(lopo_rows)
        lopo.to_csv(out / "leave_one_person_out.csv", index=False)
        metrics["leave_one_person_out"] = (
            lopo.groupby("model")[["accuracy", "f1_macro"]].agg(["mean", "std"]).round(3)
            .pipe(lambda d: {m: {f"{c[0]}_{c[1]}": float(v) for c, v in row.items()} for m, row in d.iterrows()}))
    for key, model in loaded.items():
        tr, te = train_test_split(np.arange(len(df)), test_size=0.25, stratify=y, random_state=config.RANDOM_SEED)
        est = clone(model).fit(X[tr], y[tr])
        random_rows.append({"model": MODEL_NAMES[key], "random_split_accuracy": round(accuracy_score(y[te], est.predict(X[te])), 3)})
    metrics["random_split_accuracy_optimistic"] = {r["model"]: r["random_split_accuracy"] for r in random_rows}

    # --- RF feature importance ---
    if "rf" in loaded:
        imp = pd.Series(loaded["rf"].feature_importances_, index=features.FEATURE_NAMES).sort_values(ascending=False).head(15)
        ax = imp[::-1].plot(kind="barh", figsize=(6, 5))
        ax.set_title("Random Forest: top 15 features\n(L/R = hand, number = landmark index, x/y/z = axis)")
        plt.tight_layout()
        plt.savefig(out / "rf_feature_importance.png", dpi=150)
        plt.close()

    # --- live test log (written by app.py) ---
    live_path = out / "live_test_log.csv"
    if live_path.exists():
        live = pd.read_csv(live_path)
        per_sign = live.groupby("intended").agg(trials=("correct", "size"), correct=("correct", "sum"))
        per_sign["success_rate"] = (per_sign["correct"] / per_sign["trials"]).round(3)
        per_sign.to_csv(out / "live_test_summary.csv")
        metrics["live_test"] = {"trials": int(len(live)), "success_rate": round(float(live["correct"].mean()), 3)}

    perf = out / "realtime_performance.json"
    if perf.exists():
        metrics["realtime_performance"] = json.loads(perf.read_text())

    (out / "metrics.json").write_text(json.dumps(metrics, indent=2))
    lines = ["# Results summary", ""]
    if meta["split_mode"] == "random_dev":
        lines += ["> **WARNING: trained with --dev-random-split. These numbers are NOT valid for the report.**", ""]
    lines += [
             f"Split mode: **{meta['split_mode']}**; test people: {meta['test_persons']}; "
             f"train rows: {metrics['n_train_rows']}, test rows: {metrics['n_test_rows']}", "",
             "## Held-out test people", "", pd.DataFrame(summary_rows).to_markdown(index=False), ""]
    if lopo_rows:
        lines += ["## Leave-one-person-out", "", pd.DataFrame(lopo_rows).to_markdown(index=False), ""]
    lines += ["## Random split (optimistic, same people in train and test)", "",
              pd.DataFrame(random_rows).to_markdown(index=False), ""]
    (out / "summary.md").write_text("\n".join(lines))
    print("\n".join(lines))
    print(f"\nAll files written to {out}")


if __name__ == "__main__":
    main()
