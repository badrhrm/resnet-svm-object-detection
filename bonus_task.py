"""
bonus_task.py
Bonus Task — Optimized SVM: Scaling and CV Hyperparameter Tuning on Augmented Data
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
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RandomizedSearchCV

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
    report_text = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3, zero_division=0)
    print(f"\nClassification Report — {model_name}\n{report_text}")

    report_path = output_dir / f"report_{model_name.lower().replace(' ', '_')}.txt"
    with open(report_path, "w") as f:
        f.write(f"Classification Report — {model_name}\n\n{report_text}")

    full_report_dict = classification_report(y_true, y_pred, target_names=CLASS_NAMES, digits=3, zero_division=0, output_dict=True)
    macro_f1_4_class = full_report_dict["macro avg"]["f1-score"]

    fg_mask = np.isin(y_true, FOREGROUND)
    fg_report = classification_report(y_true[fg_mask], y_pred[fg_mask], labels=FOREGROUND, target_names=["person", "car", "truck"], digits=3, zero_division=0, output_dict=True)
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
    output_dir = Path("outputs/bonus")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading validation features...")
    X_val, y_val, boxes_val, ids_val = load_features(data_dir / "features_val.npz")
    ground_truth_df = build_ground_truth_df(data_dir / "regions.csv", image_ids=set(ids_val.tolist()))

    print("Loading augmented training features (Task 2a)...")
    aug_file = data_dir / "features_train_augmented.npz"
    if aug_file.exists():
        X_train, y_train, _, _ = load_features(aug_file)
    else:
        print("[!] Warning: Augmented data not found. Falling back to original train data.")
        X_train, y_train, _, _ = load_features(data_dir / "features_train.npz")

    # ------------------------------------------------------------------
    # Step 1: Standard Scaling
    # ------------------------------------------------------------------
    print("\n--- Applying StandardScaler ---")
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    joblib.dump(scaler, output_dir / "standard_scaler.joblib")
    print("  Data scaled and scaler saved.")

    # ------------------------------------------------------------------
    # Step 2: Tune and Train the Optimized Linear SVM
    # ------------------------------------------------------------------
    print("\nCreating a 15,000-sample subset for rapid Hyperparameter Tuning...")
    subset_size = min(15000, len(X_train_scaled))
    rng = np.random.default_rng(42)
    indices = rng.choice(len(X_train_scaled), size=subset_size, replace=False)
    X_tune, y_tune = X_train_scaled[indices], y_train[indices]

    print("\n--- Tuning LinearSVC (Finding the best 'C' parameter) ---")
    svm_params = {'C': [0.001, 0.01, 0.1, 1.0, 10.0]}
    
    svm_search = RandomizedSearchCV(
        LinearSVC(max_iter=2000, dual=False, random_state=42), 
        param_distributions=svm_params, n_iter=5, cv=3, scoring='f1_macro', n_jobs=-1, random_state=42
    )
    svm_search.fit(X_tune, y_tune)
    best_c = svm_search.best_params_['C']
    print(f"  Best SVM C value found: {best_c}")

    print("  Training Final Tuned SVM on FULL scaled dataset...")
    best_svm = LinearSVC(C=best_c, max_iter=3000, dual=False, random_state=42)
    best_svm.fit(X_train_scaled, y_train)

    joblib.dump(best_svm, output_dir / "svm_optimized.joblib")

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    print(f"\nEvaluating SVM Optimized (Scaled + Tuned)...")
    
    model_name = "SVM Optimized (Scaled + Tuned)"
    y_pred = best_svm.predict(X_val_scaled)
    confidence = best_svm.decision_function(X_val_scaled).max(axis=1)

    macro_f1_4_class, fg_macro_f1 = print_classification_report(y_val, y_pred, model_name, output_dir)

    cm = confusion_matrix(y_val, y_pred, labels=[0, 1, 2, 3])
    plot_confusion_matrix(cm, title=f"Confusion Matrix — {model_name}",
                          output_path=output_dir / "cm_svm_optimized.png")

    preds_df = build_predictions_df(ids_val, boxes_val, y_pred, confidence, y_val)
    preds_df.to_csv(output_dir / "predictions_svm_optimized.csv", index=False)
    
    print(f"  mAP evaluation for {model_name}:")
    detection_results = evaluate_detection(preds_df, ground_truth_df, verbose=False)

    per_class = detection_results.get("map_per_class", [])
    results = {
        model_name: {
            "best_c_parameter":   best_c,
            "macro_f1_4_classes": round(macro_f1_4_class, 4),
            "fg_macro_f1":        round(fg_macro_f1, 4),
            "map":                round(detection_results.get("map", 0), 4),
            "map_per_class": {
                "person": round(per_class[0], 4) if len(per_class) > 0 else float("nan"),
                "car":    round(per_class[1], 4) if len(per_class) > 1 else float("nan"),
                "truck":  round(per_class[2], 4) if len(per_class) > 2 else float("nan"),
            }
        }
    }

    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nBonus task complete. Results saved to outputs/bonus/results.json")
    print("Run `compare.py` to see your final leaderboard!")

if __name__ == "__main__":
    main()