"""
task4.py
Task 4 — Decision Tree Depth Analysis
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
from sklearn.tree import DecisionTreeClassifier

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

    report_path = output_dir / f"report_{model_name.lower().replace(' ', '_')}.txt"
    with open(report_path, "w") as f:
        f.write(f"Classification Report — {model_name}\n\n{report_text}")

    full_report_dict = classification_report(
        y_true, y_pred, target_names=CLASS_NAMES, digits=3, zero_division=0, output_dict=True
    )
    macro_f1_4_class = full_report_dict["macro avg"]["f1-score"]

    fg_mask = np.isin(y_true, FOREGROUND)
    fg_report = classification_report(
        y_true[fg_mask], y_pred[fg_mask], labels=FOREGROUND,
        target_names=["person", "car", "truck"], digits=3, zero_division=0, output_dict=True
    )
    fg_macro_f1 = fg_report["macro avg"]["f1-score"]
    
    print(f"  Macro F1 (All 4 classes) : {macro_f1_4_class:.3f}")
    print(f"  Foreground-only macro F1 : {fg_macro_f1:.3f}\n")
    return macro_f1_4_class, fg_macro_f1

def get_f1_scores(y_true, y_pred):
    """Fast helper just to grab F1 scores during the loop without printing."""
    full_report_dict = classification_report(y_true, y_pred, labels=[0, 1, 2, 3], digits=3, zero_division=0, output_dict=True)
    macro_f1_4_class = full_report_dict["macro avg"]["f1-score"]
    
    fg_mask = np.isin(y_true, FOREGROUND)
    fg_report = classification_report(y_true[fg_mask], y_pred[fg_mask], labels=FOREGROUND, digits=3, zero_division=0, output_dict=True)
    fg_macro_f1 = fg_report["macro avg"]["f1-score"]
    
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
    output_dir = Path("outputs/task4")
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading features...")
    X_train, y_train, _, _ = load_features(data_dir / "features_train.npz")
    X_val, y_val, boxes_val, ids_val = load_features(data_dir / "features_val.npz")
    ground_truth_df = build_ground_truth_df(data_dir / "regions.csv", image_ids=set(ids_val.tolist()))

    depths = [1, 2, 3, 5, 8, 12, 20, None]
    
    table_data = []
    
    best_depth = None
    best_val_fg_f1 = -1
    best_tree_model = None

    print("\nTraining Decision Trees at various depths...")
    
    # 1. Train and evaluate at each depth
    for d in depths:
        depth_str = str(d) if d is not None else "None (Unlimited)"
        print(f"  Training max_depth = {depth_str}...")
        
        tree = DecisionTreeClassifier(max_depth=d, random_state=42)
        tree.fit(X_train, y_train)
        
        # Predict on Train
        y_train_pred = tree.predict(X_train)
        train_4_class_f1, train_fg_f1 = get_f1_scores(y_train, y_train_pred)
        
        # Predict on Validation
        y_val_pred = tree.predict(X_val)
        val_4_class_f1, val_fg_f1 = get_f1_scores(y_val, y_val_pred)
        
        print(f"    Train FG F1: {train_fg_f1:.4f} | Val FG F1: {val_fg_f1:.4f}")
        
        # Save data for the final CSV Table
        table_data.append({
            "Max Depth": d if d is not None else "None",
            "Train Macro F1 (4-Class)": round(train_4_class_f1, 4),
            "Val Macro F1 (4-Class)": round(val_4_class_f1, 4),
            "Train FG F1 (3-Class)": round(train_fg_f1, 4),
            "Val FG F1 (3-Class)": round(val_fg_f1, 4)
        })
        
        # Track the best model based on Foreground Validation F1
        if val_fg_f1 > best_val_fg_f1:
            best_val_fg_f1 = val_fg_f1
            best_depth = d
            best_tree_model = tree

    # 2. Save the Table as a CSV
    df_table = pd.DataFrame(table_data)
    csv_table_path = output_dir / "decision_tree_depth_table.csv"
    df_table.to_csv(csv_table_path, index=False)
    print(f"\nSaved F1 score table to {csv_table_path}")

    # 3. Plot the Bias-Variance Tradeoff Curve
    print("Generating Bias-Variance Tradeoff Plot...")
    plot_depths = [d if d is not None else 25 for d in depths]
    x_ticks_labels = [str(d) if d is not None else "None" for d in depths]

    plt.figure(figsize=(8, 5))
    # Using the Foreground F1 for the plot as it is our primary evaluation metric
    plt.plot(plot_depths, df_table["Train FG F1 (3-Class)"], marker='o', label='Train FG F1', color='blue')
    plt.plot(plot_depths, df_table["Val FG F1 (3-Class)"], marker='s', label='Validation FG F1', color='orange')
    
    plt.xticks(ticks=plot_depths, labels=x_ticks_labels)
    plt.title("Decision Tree: Bias-Variance Tradeoff (Foreground F1)")
    plt.xlabel("Maximum Depth")
    plt.ylabel("Foreground Macro F1 Score")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.7)
    
    plot_path = output_dir / "bias_variance_tradeoff.png"
    plt.tight_layout()
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"  Saved plot to {plot_path}")

    # 4. Evaluate the Best Tree and Save Results
    print(f"\nEvaluating Best Decision Tree (max_depth={best_depth}) for final results...")
    
    model_name = "Best Decision Tree"
    
    # Save the best model
    model_path = output_dir / "best_decision_tree.joblib"
    joblib.dump(best_tree_model, model_path)
    print(f"  Saved best model to: {model_path}")
    
    y_pred = best_tree_model.predict(X_val)
    confidence = best_tree_model.predict_proba(X_val).max(axis=1)

    # Use upgraded report function
    macro_f1_4_class, fg_macro_f1 = print_classification_report(y_val, y_pred, model_name, output_dir)

    cm = confusion_matrix(y_val, y_pred, labels=[0, 1, 2, 3])
    plot_confusion_matrix(cm, title=f"Confusion Matrix — {model_name} (depth={best_depth})",
                          output_path=output_dir / "cm_best_decision_tree.png")

    preds_df = build_predictions_df(ids_val, boxes_val, y_pred, confidence, y_val)
    preds_df.to_csv(output_dir / "predictions_best_decision_tree.csv", index=False)
    
    print(f"  mAP evaluation for {model_name}:")
    detection_results = evaluate_detection(preds_df, ground_truth_df, verbose=False)

    per_class = detection_results.get("map_per_class", [])
    results = {
        model_name: {
            "best_depth": best_depth,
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
    print(f"\nTask 4 complete. Results saved to outputs/task4/results.json")

if __name__ == "__main__":
    main()