"""
optional_task.py
Optional Task — Feature Space Visualization (t-SNE and UMAP)
"""

import argparse
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from sklearn.manifold import TSNE
import umap
from imblearn.over_sampling import SMOTE

LABEL_NAMES = {0: "background", 1: "person", 2: "car", 3: "truck"}
CLASS_NAMES = ["background", "person", "car", "truck"]
COLORS = ["#d3d3d3", "#1f77b4", "#ff7f0e", "#2ca02c"] # Light grey for bg, standard colors for fg

def load_features(path):
    data = np.load(path)
    return data["features"], data["labels"]

def subsample_data(X, y, samples_per_class=500, random_state=42):
    """Randomly subsamples the data to keep visualization fast and balanced."""
    rng = np.random.default_rng(random_state)
    X_sub, y_sub = [], []
    for class_idx in [0, 1, 2, 3]:
        idx = np.where(y == class_idx)[0]
        if len(idx) > samples_per_class:
            idx = rng.choice(idx, samples_per_class, replace=False)
        X_sub.append(X[idx])
        y_sub.append(y[idx])
    return np.vstack(X_sub), np.concatenate(y_sub)

def plot_projection(X_2d, y, title, output_path, is_synthetic=None):
    """Plots the 2D projected data. If is_synthetic is provided, highlights SMOTE points."""
    plt.figure(figsize=(10, 8))
    for class_idx, class_name in LABEL_NAMES.items():
        mask = y == class_idx
        
        if is_synthetic is not None:
            # Plot real points as circles
            real_mask = mask & ~is_synthetic
            if np.any(real_mask):
                alpha = 0.3 if class_idx == 0 else 0.5
                plt.scatter(X_2d[real_mask, 0], X_2d[real_mask, 1], 
                            c=COLORS[class_idx], label=f"{class_name} (Real)", 
                            alpha=alpha, edgecolors='none', s=20, marker='o')
            
            # Plot synthetic points as bold 'X' markers
            syn_mask = mask & is_synthetic
            if np.any(syn_mask):
                plt.scatter(X_2d[syn_mask, 0], X_2d[syn_mask, 1], 
                            c=COLORS[class_idx], label=f"{class_name} (SMOTE)", 
                            alpha=1.0, edgecolors='black', linewidth=0.5, s=40, marker='X')
        else:
            # Standard plotting
            alpha = 0.3 if class_idx == 0 else 0.8
            plt.scatter(X_2d[mask, 0], X_2d[mask, 1], 
                        c=COLORS[class_idx], label=class_name, 
                        alpha=alpha, edgecolors='none', s=20)
    
    plt.title(title, fontsize=14)
    # Put legend outside the plot so it doesn't cover data points
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', markerscale=1.5)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {output_path}")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", default="./coco_filtered")
    args = parser.parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path("outputs/optional")
    output_dir.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # 1. Validation Set (Original Features)
    # ---------------------------------------------------------
    print("Loading Validation features...")
    X_val, y_val = load_features(data_dir / "features_val.npz")
    X_val_sub, y_val_sub = subsample_data(X_val, y_val, samples_per_class=400)

    print("\nRunning t-SNE on Validation set...")
    X_val_tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto').fit_transform(X_val_sub)
    plot_projection(X_val_tsne, y_val_sub, "Validation Set - t-SNE", output_dir / "tsne_val.png")

    print("Running UMAP on Validation set...")
    X_val_umap = umap.UMAP(n_components=2, random_state=42).fit_transform(X_val_sub)
    plot_projection(X_val_umap, y_val_sub, "Validation Set - UMAP", output_dir / "umap_val.png")

    # ---------------------------------------------------------
    # 2. Training Set - Image Augmentation (Task 2a)
    # ---------------------------------------------------------
    print("\nLoading Augmented Training features (Task 2a)...")
    aug_file = data_dir / "features_train_augmented.npz"
    if aug_file.exists():
        X_aug, y_aug = load_features(aug_file)
        X_aug_sub, y_aug_sub = subsample_data(X_aug, y_aug, samples_per_class=400)

        print("Running t-SNE on Augmented Image Data...")
        X_aug_tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto').fit_transform(X_aug_sub)
        plot_projection(X_aug_tsne, y_aug_sub, "Image Augmentation (Task 2a) - t-SNE", output_dir / "tsne_aug.png")
        
        print("Running UMAP on Augmented Image Data...")
        X_aug_umap = umap.UMAP(n_components=2, random_state=42).fit_transform(X_aug_sub)
        plot_projection(X_aug_umap, y_aug_sub, "Image Augmentation (Task 2a) - UMAP", output_dir / "umap_aug.png")
    else:
        print("  Skipping Augmented visualizations (features_train_augmented.npz not found).")

    # ---------------------------------------------------------
    # 3. Training Set - SMOTE Synthesized (Task 2b)
    # ---------------------------------------------------------
    print("\nGenerating SMOTE features (Task 2b) for Visualization...")
    X_train, y_train = load_features(data_dir / "features_train.npz")
    
    # Take a small sample of train, apply SMOTE to it, then plot.
    X_train_sub, y_train_sub = subsample_data(X_train, y_train, samples_per_class=300)
    
    # Balance foreground classes up to 600 to show 300 real and 300 synthetic points
    smote_strategy = {1: 600, 2: 600, 3: 600}
    smote = SMOTE(sampling_strategy=smote_strategy, random_state=42)
    X_smote, y_smote = smote.fit_resample(X_train_sub, y_train_sub)
    
    # Create a boolean array: True if the point was synthetically generated by SMOTE
    is_synthetic = np.zeros(len(y_smote), dtype=bool)
    is_synthetic[len(y_train_sub):] = True

    print("Running t-SNE on SMOTE Data...")
    X_smote_tsne = TSNE(n_components=2, random_state=42, init='pca', learning_rate='auto').fit_transform(X_smote)
    plot_projection(X_smote_tsne, y_smote, "SMOTE Features (Task 2b) - t-SNE", output_dir / "tsne_smote.png", is_synthetic)

    print("Running UMAP on SMOTE Data...")
    X_smote_umap = umap.UMAP(n_components=2, random_state=42).fit_transform(X_smote)
    plot_projection(X_smote_umap, y_smote, "SMOTE Features (Task 2b) - UMAP", output_dir / "umap_smote.png", is_synthetic)

    print("\nOptional Task visualizations complete!")

if __name__ == "__main__":
    main()