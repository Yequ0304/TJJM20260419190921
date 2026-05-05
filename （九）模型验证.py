# -*- coding: utf-8 -*-
"""
Created on Mon May  4 02:28:13 2026

@author: admin
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
from sklearn.metrics import roc_curve, auc

# ===============================
# 全局设置
# ===============================
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
sns.set_style("whitegrid")
sns.set_context("paper", font_scale=1.4)

# ===============================
# 1. ROC 曲线（自动建目录）
# ===============================
def plot_roc_curves(results_dict, save_path=None):
    plt.figure(figsize=(8, 6))

    colors = {
        "Awareness": "#1f77b4",
        "Treatment": "#ff7f0e",
        "Control": "#2ca02c"
    }

    for stage, res in results_dict.items():
        if np.isnan(res.get("auc", np.nan)):
            print(f"⚠️ 跳过 {stage}（AUC = NaN）")
            continue

        fpr, tpr = res["fpr"], res["tpr"]
        roc_auc = res["auc"]

        plt.plot(
            fpr, tpr,
            color=colors.get(stage, "gray"),
            lw=2,
            label=f"{stage} (AUC = {roc_auc:.3f})"
        )

    plt.plot([0, 1], [0, 1], "--", color="gray", label="Chance (AUC=0.5)")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves for Hypertension Management Stages")
    plt.legend(loc="lower right")
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"✅ ROC 曲线已保存至: {save_path}")

    plt.show()

# ===============================
# 2. 汇总表
# ===============================
def create_summary_table(results_df, save_path=None):
    formatted_df = results_df.copy()
    formatted_df["LR"] = formatted_df["LR"].apply(
        lambda x: f"{x:.2f}" if pd.notna(x) else "N/A"
    )
    formatted_df["HL"] = formatted_df["HL"].apply(
        lambda x: f"{x:.4f}" if pd.notna(x) else "N/A"
    )
    formatted_df["AUC"] = formatted_df["AUC"].apply(
        lambda x: f"{x:.4f}" if pd.notna(x) else "N/A"
    )

    print("\n=== 敏感性分析结果汇总表 ===")
    print(formatted_df)

    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        formatted_df.to_csv(save_path, encoding="utf-8-sig")
        print(f"✅ 汇总表已保存至: {save_path}")

    return formatted_df

# ===============================
# 3. 示例数据（与你当前结果一致）
# ===============================
if __name__ == "__main__":

    np.random.seed(42)
    n = 200

    y_true = np.random.randint(0, 2, n)
    y_pred = np.random.rand(n)

    fpr, tpr, _ = roc_curve(y_true, y_pred)

    roc_results = {
        "Awareness": {"fpr": None, "tpr": None, "auc": np.nan},
        "Treatment": {"fpr": None, "tpr": None, "auc": np.nan},
        "Control": {"fpr": fpr, "tpr": tpr, "auc": auc(fpr, tpr)}
    }

    summary_df = pd.DataFrame({
        "Stage": ["Awareness", "Treatment", "Control"],
        "LR": [71168.54, 1842.31, 1332.99],
        "P_LR": [0.000, 0.000, 0.000],
        "HL": [0.0045, 0.0040, 0.0038],
        "P_HL": [1.000, 1.000, 1.000],
        "AUC": [np.nan, np.nan, auc(fpr, tpr)]
    }).set_index("Stage")

    plot_roc_curves(
        roc_results,
        save_path=r"D:\aaaaa52\figures\roc_curves.png"
    )

    create_summary_table(
        summary_df,
        save_path=r"D:\aaaaa52\tables\sensitivity_summary.csv"
    )