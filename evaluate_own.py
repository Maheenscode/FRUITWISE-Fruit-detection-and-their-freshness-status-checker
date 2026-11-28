"""Evaluate the models and the multi-image workflow on your own photos.

Usage:
    python evaluate_own.py own_predictions.csv metadata.csv

!! Edit the COLUMN NAMES below to match the files Maheen produces. !!

metadata.csv     : filename, item_id, fruit, item_condition, photo_label,
                   rot_visible, angle
own_predictions.csv : filename + predicted fruit + predicted freshness + probability
"""
import sys
from itertools import groupby

import pandas as pd
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix)

from decision import FRESH, ROTTEN, run_workflow

# ---- edit these to match the CSV headers --------------------------------
COL_FILE = "filename"
COL_PRED_FRUIT = "predicted_fruit"
COL_PRED_FRESH = "predicted_freshness"
COL_PROB = "probability"
COL_ITEM, COL_FRUIT = "item_id", "fruit"
COL_ITEM_COND, COL_PHOTO_LABEL = "item_condition", "photo_label"
COL_ROT_VISIBLE = "rot_visible"
# -------------------------------------------------------------------------


def norm(s):
    return s.astype(str).str.strip().str.lower()


def load(pred_path, meta_path):
    pred = pd.read_csv(pred_path)
    meta = pd.read_csv(meta_path)
    df = meta.merge(pred, on=COL_FILE, how="inner")
    if len(df) < len(meta):
        print(f"WARNING: {len(meta) - len(df)} metadata rows have no prediction.")
    for c in (COL_FRUIT, COL_PRED_FRUIT, COL_ITEM_COND,
              COL_PHOTO_LABEL, COL_PRED_FRESH):
        df[c] = norm(df[c])
    return df


def per_image_metrics(df):
    print("\n=== Model 1: fruit type on own photos ===")
    print("Accuracy:", round(accuracy_score(df[COL_FRUIT], df[COL_PRED_FRUIT]), 3))
    print(classification_report(df[COL_FRUIT], df[COL_PRED_FRUIT], zero_division=0))

    print("=== Model 2: freshness on own photos (label = what is visible) ===")
    labels = ["fresh", "rotten"]
    print("Accuracy:", round(accuracy_score(df[COL_PHOTO_LABEL], df[COL_PRED_FRESH]), 3))
    print("Confusion matrix (rows = actual, cols = predicted; fresh, rotten):")
    print(confusion_matrix(df[COL_PHOTO_LABEL], df[COL_PRED_FRESH], labels=labels))
    rotten = df[df[COL_PHOTO_LABEL] == "rotten"]
    if len(rotten):
        miss = (rotten[COL_PRED_FRESH] == "fresh").mean()
        print(f"Rotten predicted as fresh: {miss:.1%} of {len(rotten)} rotten photos")
    print(classification_report(df[COL_PHOTO_LABEL], df[COL_PRED_FRESH],
                                labels=labels, zero_division=0))


def make_lookup(group):
    """Predictors that replay saved predictions instead of running a model."""
    fruit = {i: (r[COL_PRED_FRUIT], r[COL_PROB]) for i, r in enumerate(group)}
    fresh = {i: (r[COL_PRED_FRESH].capitalize(), r[COL_PROB])
             for i, r in enumerate(group)}
    return (lambda i: fruit[i]), (lambda i: fresh[i])


def workflow_tests(df):
    items = {k: list(g.to_dict("records"))
             for k, g in df.groupby(COL_ITEM)}

    # Test 1: normal groups -------------------------------------------------
    print("\n=== Workflow test 1: groups of the same item ===")
    rows = []
    for item, group in items.items():
        if not 2 <= len(group) <= 3:
            continue
        pf, pz = make_lookup(group)
        res = run_workflow(list(range(len(group))), pf, pz)
        rows.append({
            "item": item,
            "true_fruit": group[0][COL_FRUIT],
            "true_condition": group[0][COL_ITEM_COND],
            "status": res["status"],
            "fruit": res["fruit"],
            "final": res["final"],
            "any_single_fresh": any(r[COL_PRED_FRESH] == "fresh" for r in group),
            "rot_hidden_in_some_angle": any(
                str(r.get(COL_ROT_VISIBLE, "")).strip().lower() == "no"
                for r in group),
        })
    out = pd.DataFrame(rows)
    if out.empty:
        print("No groups of 2-3 photos found.")
        return
    print(out.to_string(index=False))

    ok = out[out["status"] == "ok"]
    print(f"\nGroups processed: {len(out)}; blocked by fruit mismatch: "
          f"{(out['status'] == 'retake').sum()}")
    if len(ok):
        correct = (ok["final"].str.lower() == ok["true_condition"]).mean()
        print(f"Final result matches the item's true condition: {correct:.1%}")
        flipped = ok[(ok["final"] == ROTTEN) & ok["any_single_fresh"]]
        print(f"KEY NUMBER: combined result is Rotten although at least one "
              f"single image said Fresh: {len(flipped)} of {len(ok)} groups")
        fresh_items = ok[ok["true_condition"] == "fresh"]
        if len(fresh_items):
            fa = (fresh_items["final"] == ROTTEN).mean()
            print(f"Truly fresh items called Rotten (false alarms): {fa:.1%}")
        rotten_items = ok[ok["true_condition"] == "rotten"]
        if len(rotten_items):
            ms = (rotten_items["final"] == FRESH).mean()
            print(f"Truly rotten items called Fresh (missed): {ms:.1%}")

    # Test 2: mismatch groups ----------------------------------------------
    print("\n=== Workflow test 2: one angle swapped from a different fruit ===")
    keys = sorted(items)
    tested = passed = 0
    for a in keys:
        other = next((b for b in keys
                      if items[b][0][COL_FRUIT] != items[a][0][COL_FRUIT]), None)
        if other is None or len(items[a]) < 2:
            continue
        group = items[a][:-1] + [items[other][0]]
        # Only meaningful if Model 1 got the other photos right
        if len({r[COL_PRED_FRUIT] for r in group}) < 2:
            continue
        pf, pz = make_lookup(group)
        res = run_workflow(list(range(len(group))), pf, pz)
        tested += 1
        passed += res["status"] == "retake"
    if tested:
        print(f"Retake requested in {passed} of {tested} mismatched groups")
    else:
        print("Could not build mismatched groups (need 2+ fruit types).")

    # Test 3: hidden rot ---------------------------------------------------
    print("\n=== Workflow test 3: hidden-rot items ===")
    hidden_all = out[out["rot_hidden_in_some_angle"]]
    if hidden_all.empty:
        print("No hidden-rot items found (rot_visible = no).")
    else:
        print(hidden_all[["item", "true_fruit", "status", "final"]]
              .to_string(index=False))
        blocked = (hidden_all["status"] == "retake").sum()
        if blocked:
            print(f"{blocked} hidden-rot item(s) were blocked by a fruit-type "
                  "mismatch, so freshness was never checked.")
        hidden = hidden_all[hidden_all["status"] == "ok"]
        if len(hidden):
            caught = (hidden["final"] == ROTTEN).mean()
            print(f"Hidden-rot items caught as Rotten: {caught:.1%} "
                  f"({(hidden['final'] == ROTTEN).sum()} of {len(hidden)})")


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    df = load(sys.argv[1], sys.argv[2])
    print(f"Loaded {len(df)} photos from {df[COL_ITEM].nunique()} items.")
    per_image_metrics(df)
    workflow_tests(df)


if __name__ == "__main__":
    main()
