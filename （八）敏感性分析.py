# -*- coding: utf-8 -*-
"""
Created on Mon May  4 02:07:23 2026

@author: admin
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt

# ===============================
# 全局设置（解决中文乱码）
# ===============================
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ===============================
# 1. 读取数据
# ===============================
BASE_DIR = r"D:\aaaaa52\analysis_data"

df_A = pd.read_csv(f"{BASE_DIR}\\stage_A_awareness_sample.csv")
df_T = pd.read_csv(f"{BASE_DIR}\\stage_T_treatment_sample.csv")
df_C = pd.read_csv(f"{BASE_DIR}\\stage_C_control_sample.csv")

print("✅ 数据加载完成")
print(f"Awareness: {df_A.shape}")
print(f"Treatment: {df_T.shape}")
print(f"Control: {df_C.shape}")

# ===============================
# 2. 定义变量（精简且对齐数据）
# ===============================
# ✅ 精简协变量，避免多重共线性
x_cols = [
    'Urban',        # 城乡 (0/1)
    'age',          # 年龄
    'male',         # 性别 (0/1)
    'education_years', # 教育年限
    'lnincome',     # 对数收入
    'comorb'        # 合并症 (0/1)
]

group_col = 'COMMID'  # 社区ID

# 各阶段的因变量
stages = {
    "Awareness": (df_A, 'H'),  # H 代表高血压状态/知晓
    "Treatment": (df_T, 'A'), # A 代表知晓后的治疗
    "Control": (df_C, 'C')    # C 代表治疗后的控制
}

# ===============================
# 3. 核心模型封装 (升级版：防完美分离)
# ===============================
def fit_stage_models(df, y_col, x_cols, group_col):
    """
    对单个阶段拟合：
    1. 带L1正则化的 Logit（防完美分离）
    2. MixedLM（社区随机截距）
    """
    required_cols = x_cols + [y_col, group_col]
    df_clean = df[required_cols].dropna()

    X = df_clean[x_cols]
    y = df_clean[y_col]
    groups = df_clean[group_col]

    model_logit = None
    try:
        X_const = sm.add_constant(X)
        # ✅ 使用 L1 正则化（Firth-type）解决完美分离
        model_logit = sm.Logit(y, X_const).fit_regularized(
            method='l1', 
            alpha=0.1,  # 惩罚系数，可根据需要调整
            disp=0
        )
    except Exception as e:
        print(f"⚠️ 普通 Logit 拟合失败: {e}")

    # MixedLM 通常对分离数据更鲁棒
    model_mixed = sm.MixedLM(y, X, groups=groups).fit(reml=False, disp=0)

    return model_logit, model_mixed

# ===============================
# 4. 似然比检验 (LRT)
# ===============================
def likelihood_ratio_test(model_logit, model_mixed):
    if model_logit is None:
        return np.nan, np.nan
    
    ll_logit = model_logit.llf
    ll_mixed = model_mixed.llf

    lr_stat = -2 * (ll_logit - ll_mixed)
    p_value = 1 - chi2.cdf(lr_stat, df=1)

    return lr_stat, p_value

# ===============================
# 5. Hosmer–Lemeshow 检验 (校准度)
# ===============================
def hosmer_lemeshow(y_true, y_pred, n_groups=10):
    data = pd.DataFrame({'y': y_true, 'p': y_pred})
    data['g'] = pd.qcut(data['p'], q=n_groups, labels=False, duplicates='drop')

    obs_exp = data.groupby('g').agg(
        n=('y', 'count'),
        obs=('y', 'sum'),
        exp=('p', 'mean')
    )

    hl = 0
    for _, row in obs_exp.iterrows():
        o = row['obs']
        e = row['n'] * row['exp']
        if e > 0 and (row['n'] - e) > 0:
            hl += (o - e)**2 / (e * (1 - e / row['n']))

    p = 1 - chi2.cdf(hl, df=n_groups - 2)
    return hl, p

# ===============================
# 6. AUC 与 ROC 曲线 (区分度)
# ===============================
def compute_auc(y_true, y_pred):
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='#7E9AC1', lw=2, label=f'ROC curve (area = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1, linestyle='--', label='Chance (AUC=0.5)')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate (1 - Specificity)')
    plt.ylabel('True Positive Rate (Sensitivity)')
    plt.title('ROC Curve')
    plt.legend(loc="lower right")
    plt.grid(True, alpha=0.3)
    plt.show()

    return roc_auc

# ===============================
# 7. 对 A / T / C 三阶段统一跑敏感性分析
# ===============================
results = {}

for stage_name, (df, y_col) in stages.items():
    print(f"\n{'='*40}")
    print(f"敏感性分析：{stage_name} 阶段")
    print(f"{'='*40}")

    logit, mixed = fit_stage_models(df, y_col, x_cols, group_col)

    # --- LRT ---
    lr, p_lr = likelihood_ratio_test(logit, mixed)
    print(f"\n似然比检验 (LRT)")
    print(f"LR 统计量 = {lr:.4f}" if not np.isnan(lr) else "LR 统计量 = N/A")
    print(f"P 值 = {p_lr:.4f}" if not np.isnan(p_lr) else "P 值 = N/A")

    # 准备预测数据
    df_clean = df[x_cols + [y_col, group_col]].dropna()
    
    # --- HL ---
    y_pred = mixed.predict(df_clean[x_cols])
    hl, p_hl = hosmer_lemeshow(df_clean[y_col], y_pred)
    print(f"\nHosmer–Lemeshow 检验")
    print(f"HL 统计量 = {hl:.4f}")
    print(f"P 值 = {p_hl:.4f}")

    # --- AUC ---
    auc_score = compute_auc(df_clean[y_col], y_pred)
    print(f"\nAUC = {auc_score:.4f}")

    results[stage_name] = {
        "LR": lr, "P_LR": p_lr,
        "HL": hl, "P_HL": p_hl,
        "AUC": auc_score
    }

# ===============================
# 8. 汇总结果
# ===============================
results_df = pd.DataFrame(results).T
print("\n\n=== 敏感性分析结果汇总 ===")
print(results_df)