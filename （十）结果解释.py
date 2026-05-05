# -*- coding: utf-8 -*-
"""
Created on Mon May  4 02:38:57 2026

@author: admin
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm

# ===============================
# 0. 读取数据
# ===============================
BASE_DIR = r"D:\aaaaa52\analysis_data"
df = pd.read_csv(f"{BASE_DIR}\\full_analysis_data.csv")

# ===============================
# 1. 变量构造（论文级）
# ===============================
df = df.rename(columns={
    'education_years': 'edu_proxy',
    'Urban': 'Urban',
    'H': 'H'
})

# ✅ 关键：删除缺失值（必须）
model_df = df[['H', 'Urban', 'edu_proxy']].dropna().copy()

# 构造 R_i（教育百分位）
model_df['R_i'] = model_df['edu_proxy'].rank(pct=True)

# ===============================
# 2. 城乡差距（OR & AME）
# ===============================
def calculate_OR_AME(data):
    X = sm.add_constant(data[['Urban', 'edu_proxy']])
    y = data['H']

    print("\n=== 城乡差距量化结果 ===")

    try:
        model = sm.Logit(y, X).fit(disp=0)
    except:
        print("使用 L1 正则化（Firth）")
        model = sm.Logit(y, X).fit_regularized(disp=0)

    beta_u = model.params['Urban']
    OR = np.exp(beta_u)

    print(f"OR = {OR:.4f}")
    print(f"城市知晓率是农村的 {OR:.2f} 倍")

    # AME
    p1 = model.predict(X)
    X0 = X.copy()
    X0['Urban'] = 0
    p0 = model.predict(X0)

    AME = np.mean(p1 - p0)
    print(f"AME = {AME:.4f} ({AME*100:.2f} 个百分点)")

    return model, OR, AME

model, OR, AME = calculate_OR_AME(model_df)

# ===============================
# 3. 公平性（CI）
# ===============================
def calculate_CI(data):
    V = data['H']
    R = data['R_i']

    mu = V.mean()
    cov = np.cov(V, R)[0, 1]

    CI = 2 * cov / mu
    print("\n=== 公平性评估 ===")
    print(f"CI = {CI:.4f}")

    if CI > 0:
        print("结论：优势群体（高教育）更有利")
    else:
        print("结论：弱势群体更有利")

    return CI

CI = calculate_CI(model_df)

# ===============================
# 4. 政策模拟（教育提升）
# ===============================
def policy_simulation(data, model):
    urban = data[data['Urban']==1]['edu_proxy'].mean()
    rural = data[data['Urban']==0]['edu_proxy'].mean()

    print("\n=== 政策模拟 ===")
    print(f"城市教育年限 = {urban:.2f}")
    print(f"农村教育年限 = {rural:.2f}")

    X1 = sm.add_constant(data[['Urban','edu_proxy']])
    p1 = model.predict(X1)

    X2 = X1.copy()
    X2.loc[X2['Urban']==0, 'edu_proxy'] = urban
    p2 = model.predict(X2)

    delta = np.mean(p2 - p1)
    print(f"Δ知晓率 = {delta:.4f} ({delta*100:.2f} 个百分点)")

    return delta

delta = policy_simulation(model_df, model)

# ===============================
# 5. 汇总
# ===============================
print("\n=== 结果汇总 ===")
print(f"OR = {OR:.4f}")
print(f"AME = {AME:.4f}")
print(f"CI = {CI:.4f}")
print(f"Δ = {delta:.4f}")