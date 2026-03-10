"""
compare.py
Final Evaluation — Compare all models across all tasks.
"""

import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

def main():
    outputs_dir = Path("outputs")
    all_results = []

    print("Gathering results from all tasks...\n")

    # Iterate through all 4 task folders (and bonus if it exists later!)
    for task_num in [1, 2, 3, 4, "bonus"]:
        task_dir = outputs_dir / f"task{task_num}" if isinstance(task_num, int) else outputs_dir / task_num
        json_file = task_dir / "results.json"

        if json_file.exists():
            with open(json_file, "r") as f:
                data = json.load(f)
            
            for model_name, metrics in data.items():
                display_name = f"Task {task_num}: {model_name}" if isinstance(task_num, int) else f"Bonus: {model_name}"
                
                if "best_depth" in metrics:
                    display_name += f" (Depth={metrics['best_depth']})"
                
                if "best_gamma" in metrics:
                    display_name += f" (Gamma={metrics['best_gamma']})"

                row = {
                    "Model": display_name,
                    "mAP Total": metrics.get("map", 0.0),
                    "Macro F1": metrics.get("fg_macro_f1", 0.0),
                    "mAP Person": metrics.get("map_per_class", {}).get("person", 0.0),
                    "mAP Car": metrics.get("map_per_class", {}).get("car", 0.0),
                    "mAP Truck": metrics.get("map_per_class", {}).get("truck", 0.0),
                }
                all_results.append(row)
        else:
            if isinstance(task_num, int):
                print(f"  [!] Warning: No results.json found for Task {task_num}.")

    if not all_results:
        print("\nNo data found! Please make sure you have run the task scripts.")
        return

    # Convert to Pandas DataFrame and sort by mAP (Primary) and F1 (Secondary)
    df = pd.DataFrame(all_results)
    df = df.sort_values(by=["mAP Total", "Macro F1"], ascending=True).reset_index(drop=True)

    # 1. Print the Table to the Console (Reversed for descending console view)
    print("\n" + "="*95)
    print(" 🏆 FINAL PROJECT SUMMARY TABLE: ALL MODELS RANKED BY mAP SCORE 🏆")
    print("="*95)
    print(df.iloc[::-1].to_string(index=False))
    print("="*95 + "\n")

    # 2. Save the Table as a CSV
    csv_path = outputs_dir / "final_comparison_table.csv"
    df.iloc[::-1].to_csv(csv_path, index=False)
    print(f"Saved numerical table to: {csv_path}")

    # 3. Generate a Grouped Bar Chart for the Report
    fig, ax = plt.subplots(figsize=(12, 8))
    
    y = np.arange(len(df["Model"]))
    height = 0.35

    # Plot both metrics side-by-side
    bars_map = ax.barh(y - height/2, df["mAP Total"], height, label='mAP Total', color='#ff7f0e', edgecolor='black')
    bars_f1 = ax.barh(y + height/2, df["Macro F1"], height, label='Macro F1 (Foreground)', color='#1f77b4', edgecolor='black')

    ax.set_xlabel('Score', fontsize=12)
    ax.set_title('Final Model Comparison: mAP vs Macro F1', fontsize=16, pad=20)
    ax.set_yticks(y)
    ax.set_yticklabels(df["Model"])
    ax.legend(loc='lower right')
    ax.grid(axis='x', linestyle='--', alpha=0.7)
    
    # Optional: adjust xlim based on your highest F1 to make the bars readable
    ax.set_xlim(0, max(df["Macro F1"].max() + 0.1, 1.0))

    # Add values to the end of bars
    for bar in bars_map:
        width = bar.get_width()
        ax.text(width + 0.005, bar.get_y() + bar.get_height()/2, f'{width:.3f}', va='center', fontsize=9)
    for bar in bars_f1:
        width = bar.get_width()
        ax.text(width + 0.005, bar.get_y() + bar.get_height()/2, f'{width:.3f}', va='center', fontsize=9)

    plt.tight_layout()
    plot_path = outputs_dir / "final_comparison_chart.png"
    plt.savefig(plot_path, dpi=150)
    plt.close()
    print(f"Saved visual grouped bar chart to: {plot_path}")

if __name__ == "__main__":
    main()