"""
task2.py
Task 2 — Class Imbalance Handling
"""

import argparse
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib   
from pathlib import Path
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import LinearSVC
from imblearn.over_sampling import SMOTE

from utils.eval_detection import evaluate_detection

LABEL_NAMES = {0: "background", 1: "person", 2: "car", 3: "truck"}
CLASS_NAMES = ["background", "person", "car", "truck"]
FOREGROUND  = [1, 2, 3]

# --- Helper Functions ---

def load_features(path):
    data = np.load(path)
    return data["features"], data["labels"], data.get("boxes"), data.get("image_ids")

def plot_confusion_matrix(cm, title, output_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, ax=ax)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title(title)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
    print(f"  Saved: {output_path}")

def print_classification_report(y_true, y_pred, model_name, output_dir):
    """Upgraded to save text reports and return both F1 scores."""
    report_text = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, digits=3, zero_division=0
    )
    print(f"\nClassification Report — {model_name}\n{report_text}")

    # Save the text report
    report_path = output_dir / f"report_{model_name.lower().replace(' ', '_')}.txt"
    with open(report_path, "w") as f:
        f.write(f"Classification Report — {model_name}\n\n{report_text}")

    # 4-class macro F1
    full_report_dict = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, digits=3, zero_division=0, output_dict=True
    )
    macro_f1_4_class = full_report_dict["macro avg"]["f1-score"]

    # Foreground-only macro F1
    fg_mask = np.isin(y_true, FOREGROUND)
    fg_report = classification_report(
        y_true[fg_mask], y_pred[fg_mask], labels=FOREGROUND,
        target_names=["person", "car", "truck"], digits=3, zero_division=0, output_dict=True
    )
    fg_macro_f1 = fg_report["macro avg"]["f1-score"]
    
    print(f"  Macro F1 (All 4 classes) : {macro_f1_4_class:.3f}")
    print(f"  Foreground-only macro F1 : {fg_macro_f1:.3f}\n")
    return macro_f1_4_class, fg_macro_f1

def build_predictions_df(image_ids, boxes, y_pred, confidence, y_true):
    return pd.DataFrame({
        "image_id": image_ids, "x1": boxes[:, 0], "y1": boxes[:, 1],
        "x2": boxes[:, 2], "y2": boxes[:, 3], "predicted_label": y_pred,
        "confidence": confidence, "true_label": y_true,
    })

def build_ground_truth_df(regions_csv, image_ids=None):
    label_map = {"person": 1, "car": 2, "truck": 3}
    df = pd.read_csv(regions_csv)
    df["class_label"] = df["class_label"].map(label_map)
    df = df.dropna(subset=["class_label"])
    df["class_label"] = df["class_label"].astype(int)
    df = df[["image_id", "x1", "y1", "x2", "y2", "class_label"]]
    if image_ids is not None:
        df = df[df["image_id"].isin(image_ids)]
    return df

# --- Main Execution ---

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./coco_filtered")
    args = parser.parse_args()

    data_dir   = Path(args.data_dir)
    output_dir = Path("outputs/task2")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading original features...")
    X_train, y_train, _, _ = load_features(data_dir / "features_train.npz")
    X_val, y_val, boxes_val, ids_val = load_features(data_dir / "features_val.npz")
    ground_truth_df = build_ground_truth_df(data_dir / "regions.csv", image_ids=set(ids_val.tolist()))

    models_to_evaluate = []

    # ------------------------------------------------------------------
    # 1. Baseline Class-Weighted SVM
    # ------------------------------------------------------------------
    print("\n--- Training Class-Weighted SVM ---")
    svm_weighted = LinearSVC(class_weight='balanced', max_iter=2000, random_state=42, dual=False)
    svm_weighted.fit(X_train, y_train)
    
    model_path = output_dir / "svm_class_weighted.joblib"
    joblib.dump(svm_weighted, model_path)
    print(f"  Saved model to: {model_path}")
    
    models_to_evaluate.append((
        "SVM Class Weighted",
        svm_weighted.predict(X_val),
        svm_weighted.decision_function(X_val).max(axis=1)
    ))

    # ------------------------------------------------------------------
    # 2. SMOTE on Feature Vectors (Task 2b)
    # ------------------------------------------------------------------
    print("\n--- Processing SMOTE Features ---")
    smote_file = data_dir / "features_train_smote.npz"
    
    if smote_file.exists():
        print(f"Loading pre-computed SMOTE features from {smote_file}...")
        data_smote = np.load(smote_file)
        X_train_smote, y_train_smote = data_smote["features"], data_smote["labels"]
    else:
        print("Calculating SMOTE (This will only happen once)...")
        unique, counts = np.unique(y_train, return_counts=True)
        counts_dict = dict(zip(unique, counts))
        max_fg_count = max([counts_dict.get(c, 0) for c in FOREGROUND])
        
        smote_strategy = {1: max_fg_count, 2: max_fg_count, 3: max_fg_count}
        smote = SMOTE(sampling_strategy=smote_strategy, random_state=42)
        X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)
        
        # Save so it never has to be recomputed
        np.savez_compressed(smote_file, features=X_train_smote, labels=y_train_smote)
        print(f"  Saved SMOTE features to: {smote_file}")

    print("Training SMOTE SVM...")
    svm_smote = LinearSVC(max_iter=2000, random_state=42, dual=False)
    svm_smote.fit(X_train_smote, y_train_smote)

    model_path = output_dir / "svm_smote.joblib"
    joblib.dump(svm_smote, model_path)
    print(f"  Saved model to: {model_path}")

    models_to_evaluate.append((
        "SVM SMOTE",
        svm_smote.predict(X_val),
        svm_smote.decision_function(X_val).max(axis=1)
    ))

    # ------------------------------------------------------------------
    # 3. Region-Level Augmentation (Task 2a)
    # ------------------------------------------------------------------
    print("\n--- Processing Augmented Features ---")
    aug_file = data_dir / "features_train_augmented.npz"
    if aug_file.exists():
        print("Loading pre-computed augmented features...")
        X_train_aug, y_train_aug, _, _ = load_features(aug_file)
        
        print("Training Augmented SVM...")
        svm_aug = LinearSVC(max_iter=2000, random_state=42, dual=False)
        svm_aug.fit(X_train_aug, y_train_aug)
        
        model_path = output_dir / "svm_augmented.joblib"
        joblib.dump(svm_aug, model_path)
        print(f"  Saved model to: {model_path}")
        
        models_to_evaluate.append((
            "SVM Augmented",
            svm_aug.predict(X_val),
            svm_aug.decision_function(X_val).max(axis=1)
        ))
    else:
        print(f"\nWARNING: {aug_file} not found! Skipping Task 2a model.")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    results = {}

    for model_name, y_pred, confidence in models_to_evaluate:
        print(f"\nEvaluating {model_name}...")
        
        # Upgraded reporting function
        macro_f1_4_class, fg_macro_f1 = print_classification_report(y_val, y_pred, model_name, output_dir)

        cm = confusion_matrix(y_val, y_pred, labels=[0, 1, 2, 3])
        plot_confusion_matrix(cm, title=f"Confusion Matrix — {model_name}",
                              output_path=output_dir / f"cm_{model_name.lower().replace(' ', '_')}.png")

        preds_df = build_predictions_df(ids_val, boxes_val, y_pred, confidence, y_val)
        csv_name = f"predictions_{model_name.lower().replace(' ', '_')}.csv"
        preds_df.to_csv(output_dir / csv_name, index=False)
        
        print(f"  mAP evaluation for {model_name}:")
        detection_results = evaluate_detection(preds_df, ground_truth_df, verbose=False)

        per_class = detection_results.get("map_per_class", [])
        results[model_name] = {
            "macro_f1_4_classes": round(macro_f1_4_class, 4),
            "fg_macro_f1":        round(fg_macro_f1, 4),
            "map":                round(detection_results.get("map", 0), 4),
            "map_per_class": {
                "person": round(per_class[0], 4) if len(per_class) > 0 else float("nan"),
                "car":    round(per_class[1], 4) if len(per_class) > 1 else float("nan"),
                "truck":  round(per_class[2], 4) if len(per_class) > 2 else float("nan"),
            }
        }

    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nTask 2 complete. Results saved to outputs/task2/results.json")

if __name__ == "__main__":
    main()