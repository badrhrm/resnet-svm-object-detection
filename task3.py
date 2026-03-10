"""
task3.py
Task 3 — SVM Kernel Comparison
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
from sklearn.kernel_approximation import RBFSampler
from sklearn.model_selection import cross_val_score

from utils.eval_detection import evaluate_detection

LABEL_NAMES = {0: "background", 1: "person", 2: "car", 3: "truck"}
CLASS_NAMES = ["background", "person", "car", "truck"]
FOREGROUND  = [1, 2, 3]

# --- Helper Functions ---

def load_features(path):
    data = np.load(path)
    return data["features"], data["labels"], data["boxes"], data["image_ids"]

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
    output_dir = Path("outputs/task3")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading original features...")
    # NOTE: We use the original features here, NOT the augmented ones.
    X_train, y_train, _, _ = load_features(data_dir / "features_train.npz")
    X_val, y_val, boxes_val, ids_val = load_features(data_dir / "features_val.npz")
    ground_truth_df = build_ground_truth_df(data_dir / "regions.csv", image_ids=set(ids_val.tolist()))

    models_to_evaluate = []

    # ------------------------------------------------------------------
    # 1. Baseline Linear SVM (from Task 1)
    # ------------------------------------------------------------------
    print("\nTraining Baseline Linear SVM...")
    svm_linear = LinearSVC(max_iter=2000, random_state=42, dual=False)
    svm_linear.fit(X_train, y_train)
    
    # Save Model
    model_path = output_dir / "svm_linear_baseline.joblib"
    joblib.dump(svm_linear, model_path)
    print(f"  Saved model to: {model_path}")

    models_to_evaluate.append((
        "SVM Linear Baseline",
        svm_linear.predict(X_val),
        svm_linear.decision_function(X_val).max(axis=1)
    ))

    # ------------------------------------------------------------------
    # 2. Approximate RBF Kernel SVM
    # ------------------------------------------------------------------
    gammas_to_test = [0.0001, 0.001, 0.01]
    best_gamma = None
    best_score = -1

    print("\nStarting Cross-Validation to find the best gamma for RBFSampler...")
    print("This will test 3 values using 3-fold cross-validation. (This takes a moment!)")
    
    # We use a smaller subset of training data for the CV since we dontt have strong hardware ressources
    subset_size = min(30000, len(X_train))
    rng = np.random.default_rng(42)
    indices = rng.choice(len(X_train), size=subset_size, replace=False)
    X_train_sub, y_train_sub = X_train[indices], y_train[indices]

    for g in gammas_to_test:
        print(f"  Testing gamma = {g}...")
        sampler = RBFSampler(gamma=g, n_components=1000, random_state=42)
        X_sub_rbf = sampler.fit_transform(X_train_sub)
        
        clf = LinearSVC(max_iter=2000, random_state=42, dual=False)
        # 3-fold cross validation
        scores = cross_val_score(clf, X_sub_rbf, y_train_sub, cv=3, scoring='f1_macro', n_jobs=-1)
        mean_score = scores.mean()
        print(f"    -> Macro F1 Score: {mean_score:.4f}")
        
        if mean_score > best_score:
            best_score = mean_score
            best_gamma = g

    print(f"\nBest gamma selected: {best_gamma}")
    
    # Now train the final model on the FULL training set using the best gamma
    print(f"Training final Approximate RBF SVM on full dataset with gamma={best_gamma}...")
    final_rbf_sampler = RBFSampler(gamma=best_gamma, n_components=1000, random_state=42)
    
    X_train_rbf = final_rbf_sampler.fit_transform(X_train)
    X_val_rbf   = final_rbf_sampler.transform(X_val)
    
    svm_rbf = LinearSVC(max_iter=2000, random_state=42, dual=False)
    svm_rbf.fit(X_train_rbf, y_train)

    # Save BOTH the model and the mathematical transformation sampler
    joblib.dump(final_rbf_sampler, output_dir / "rbf_sampler.joblib")
    joblib.dump(svm_rbf, output_dir / "svm_approximate_rbf.joblib")
    print(f"  Saved RBF sampler and SVM model to .joblib files")

    models_to_evaluate.append((
        "SVM Approximate RBF",
        svm_rbf.predict(X_val_rbf),
        svm_rbf.decision_function(X_val_rbf).max(axis=1)
    ))

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    results = {}

    for model_name, y_pred, confidence in models_to_evaluate:
        print(f"\nEvaluating {model_name}...")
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
        
        # Build the results dictionary
        model_results = {
            "macro_f1_4_classes": round(macro_f1_4_class, 4),
            "fg_macro_f1":        round(fg_macro_f1, 4),
            "map":                round(detection_results.get("map", 0), 4),
            "map_per_class": {
                "person": round(per_class[0], 4) if len(per_class) > 0 else float("nan"),
                "car":    round(per_class[1], 4) if len(per_class) > 1 else float("nan"),
                "truck":  round(per_class[2], 4) if len(per_class) > 2 else float("nan"),
            }
        }
        
        # Explicitly save the best_gamma to the JSON for easy reporting
        if "RBF" in model_name:
            model_results["best_gamma"] = best_gamma
            
        results[model_name] = model_results

    with open(output_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nTask 3 complete. Results saved to outputs/task3/results.json")

if __name__ == "__main__":
    main()