"""Train the Random Forest (core model) and the MLP (comparison model).

Key idea: the data is split BY PERSON. Some people are held out completely as the
test set, so the test result shows how the model works for NEW signers. Settings
(number of trees etc.) are tuned only on the training people with GroupKFold, so the
test people are never used for tuning.

Usage:
    python train.py                         # hold out 1 person (chosen with a fixed seed)
    python train.py --test-persons sara     # choose the test person(s) yourself
    python train.py --dev-random-split      # ONLY for early testing with 1-2 people (not valid for results)
"""
import argparse
import json
import platform
import time

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold, StratifiedKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from signbridge import config, features
from pathlib import Path


def load_data(path):
    df = pd.read_csv(path)
    missing = [c for c in ["person", "sign"] + features.FEATURE_NAMES if c not in df.columns]
    if missing:
        raise SystemExit(f"{path} is missing columns, e.g. {missing[:3]}")
    return df


def choose_test_persons(persons, n_test, seed):
    shuffled = sorted(persons)
    np.random.RandomState(seed).shuffle(shuffled)
    return sorted(shuffled[:n_test])


def make_models(fast=False):
    """Return {name: (estimator, parameter_grid)}."""
    rf_grid = {"n_estimators": [100, 200], "max_depth": [None, 15]} if fast else {
        "n_estimators": [100, 200, 300], "max_depth": [None, 10, 20], "min_samples_leaf": [1, 3]}
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(max_iter=600, early_stopping=True, random_state=config.RANDOM_SEED))
    mlp_grid = {"mlpclassifier__hidden_layer_sizes": [(64,), (64, 32)]} if fast else {
        "mlpclassifier__hidden_layer_sizes": [(64,), (128,), (64, 32)],
        "mlpclassifier__alpha": [1e-4, 1e-3, 1e-2]}
    rf = RandomForestClassifier(random_state=config.RANDOM_SEED, n_jobs=-1)
    return {"rf": (rf, rf_grid), "mlp": (mlp, mlp_grid)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(config.DATA_PATH))
    ap.add_argument("--models-dir", default=str(config.MODELS_DIR))
    ap.add_argument("--test-persons", nargs="*", default=None)
    ap.add_argument("--n-test-persons", type=int, default=1)
    ap.add_argument("--dev-random-split", action="store_true")
    ap.add_argument("--fast", action="store_true", help="smaller tuning grid (quick check)")
    args = ap.parse_args(argv)

    models_dir = Path(args.models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    df = load_data(args.data)
    persons = sorted(df["person"].unique())
    X = df[features.FEATURE_NAMES].to_numpy(dtype=np.float32)
    y = df["sign"].to_numpy()
    print(f"{len(df)} rows, {len(persons)} people, {len(set(y))} signs")

    if args.dev_random_split:
        print("\n*** WARNING: random split. Frames from the same person end up in both train and test,")
        print("*** so accuracy will look too high. Do NOT use these numbers in the report.\n")
        idx = np.arange(len(df))
        train_idx, test_idx = train_test_split(idx, test_size=0.25, stratify=y, random_state=config.RANDOM_SEED)
        cv, groups, test_persons = StratifiedKFold(3, shuffle=True, random_state=config.RANDOM_SEED), None, []
        split_mode = "random_dev"
    else:
        if len(persons) < 3:
            raise SystemExit(
                f"Only {len(persons)} person(s) in the data. A person-wise split needs at least 3 "
                "(ideally 4-5). Record more people, or use --dev-random-split for early testing only.")
        test_persons = sorted(args.test_persons) if args.test_persons else choose_test_persons(
            persons, args.n_test_persons, config.RANDOM_SEED)
        unknown = set(test_persons) - set(persons)
        if unknown:
            raise SystemExit(f"Unknown test person(s): {unknown}. Available: {persons}")
        is_test = df["person"].isin(test_persons).to_numpy()
        train_idx, test_idx = np.where(~is_test)[0], np.where(is_test)[0]
        n_train_people = len(persons) - len(test_persons)
        cv = GroupKFold(n_splits=min(4, n_train_people))
        groups = df["person"].to_numpy()[train_idx]
        split_mode = "by_person"
        print(f"Test people (never used for training or tuning): {test_persons}")

    print(f"Train rows: {len(train_idx)}   Test rows: {len(test_idx)}")
    meta = {
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "split_mode": split_mode,
        "train_persons": [p for p in persons if p not in test_persons],
        "test_persons": test_persons,
        "test_row_idx": [int(i) for i in test_idx] if split_mode == "random_dev" else None,
        "signs": sorted(set(y)),
        "feature_names": features.FEATURE_NAMES,
        "seed": config.RANDOM_SEED,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "best_params": {}, "cv_macro_f1": {},
    }

    for name, (estimator, grid) in make_models(args.fast).items():
        print(f"\nTuning {name} ...")
        search = GridSearchCV(estimator, grid, cv=cv, scoring="f1_macro", n_jobs=-1, refit=True)
        search.fit(X[train_idx], y[train_idx], groups=groups)
        print(f"  best params: {search.best_params_}")
        print(f"  cross-validated macro F1 (validation people): {search.best_score_:.3f}")
        joblib.dump(search.best_estimator_, models_dir / f"{name}.joblib")
        meta["best_params"][name] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in search.best_params_.items()}
        meta["cv_macro_f1"][name] = round(float(search.best_score_), 4)

    (models_dir / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"\nSaved models and meta.json to {models_dir}. Next: python evaluate.py")


if __name__ == "__main__":
    main()
