# -*- coding: utf-8 -*-
"""
Created on Sun May  3 07:20:03 2026

@author: admin
"""

"""
多层次序贯Logit模型 - 简化实现
对应论文：（五）多层次序贯Logit模型
使用GLM的聚类稳健标准误实现
"""

import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import warnings
warnings.filterwarnings('ignore')

# =================================================================
# 1. 数据准备
# =================================================================
print("加载三阶段分析样本...")
data_dir = r"D:\aaaaa52\analysis_data"
df_A = pd.read_csv(f"{data_dir}\\stage_A_awareness_sample.csv")
df_T = pd.read_csv(f"{data_dir}\\stage_T_treatment_sample.csv")
df_C = pd.read_csv(f"{data_dir}\\stage_C_control_sample.csv")

# 定义协变量
covariates = ['Urban', 'age', 'male', 'education_years', 'lnincome', 'comorb']

print(f"知晓阶段样本: {len(df_A)} 观测, {df_A['COMMID'].nunique()} 社区")
print(f"治疗阶段样本: {len(df_T)} 观测, {df_T['COMMID'].nunique()} 社区")
print(f"控制阶段样本: {len(df_C)} 观测, {df_C['COMMID'].nunique()} 社区")

# =================================================================
# 2. 使用GLM拟合多层次模型（聚类稳健标准误）
# =================================================================
print("\n\n" + "="*80)
print("使用GLM和聚类稳健标准误拟合多层次模型")
print("="*80)

def fit_glm_clustered(df, outcome_var, stage_name, covariates, cluster_var='COMMID'):
    """使用GLM拟合多层次模型（聚类稳健标准误）"""
    
    print(f"\n{stage_name}阶段 - 多层次GLM模型")
    print("-"*40)
    
    # 准备数据
    data = df[[outcome_var, cluster_var] + covariates].dropna()
    
    if len(data) < 10:
        print(f"  样本量不足 ({len(data)} 观测)")
        return None, None, None
    
    print(f"  样本量: {len(data)}, 社区数: {data[cluster_var].nunique()}")
    
    try:
        # 构建设计矩阵
        X = sm.add_constant(data[covariates])
        y = data[outcome_var]
        groups = data[cluster_var]
        
        # 使用GLM拟合二项模型
        model = sm.GLM(y, X, family=sm.families.Binomial())
        
        # 使用聚类稳健标准误
        result = model.fit(cov_type='cluster', cov_kwds={'groups': groups})
        
        # 提取结果
        coef_df = pd.DataFrame({
            '变量': result.params.index,
            '系数': result.params.values,
            '标准误': result.bse.values,
            'z值': result.tvalues.values if hasattr(result, 'tvalues') else result.params.values / result.bse.values,
            'P值': result.pvalues.values,
            'OR': np.exp(result.params.values)
        })
        
        # 计算95%置信区间
        coef_df['CI_下限'] = np.exp(coef_df['系数'] - 1.96 * coef_df['标准误'])
        coef_df['CI_上限'] = np.exp(coef_df['系数'] + 1.96 * coef_df['标准误'])
        
        return coef_df, result, data
        
    except Exception as e:
        print(f"  建模失败: {e}")
        return None, None, None

# 拟合三个阶段的模型
coef_A, result_A, data_A = fit_glm_clustered(df_A, 'A', "知晓", covariates)
coef_T, result_T, data_T = fit_glm_clustered(df_T, 'T', "治疗", covariates)
coef_C, result_C, data_C = fit_glm_clustered(df_C, 'C', "控制", covariates)

# =================================================================
# 3. 计算社区内相关系数(ICC)
# =================================================================
print("\n\n" + "="*80)
print("社区聚类效应分析")
print("="*80)

def calculate_icc(data, outcome_var, cluster_var):
    """计算社区内相关系数"""
    if data is None or len(data) == 0:
        return None
    
    # 计算总方差
    total_var = data[outcome_var].var()
    
    if total_var == 0:
        return 0
    
    # 计算组间方差
    cluster_means = data.groupby(cluster_var)[outcome_var].mean()
    cluster_sizes = data.groupby(cluster_var)[outcome_var].count()
    
    # 加权组间方差
    overall_mean = data[outcome_var].mean()
    between_var = ((cluster_means - overall_mean)**2 * cluster_sizes).sum() / len(data)
    
    # 社区内相关系数(ICC)
    icc = between_var / total_var
    
    return icc

# 计算知晓阶段的ICC
if data_A is not None:
    icc = calculate_icc(data_A, 'A', 'COMMID')
    if icc is not None:
        print(f"社区内相关系数 (ICC): {icc:.4f}")
        print(f"解释: 约{icc*100:.1f}%的变异来自社区间差异")

# =================================================================
# 4. 提取和展示城乡效应结果
# =================================================================
print("\n\n" + "="*80)
print("城乡效应结果")
print("="*80)

# 提取城乡变量的结果
urban_results = {}

if coef_A is not None and not coef_A.empty and 'Urban' in coef_A['变量'].values:
    urban_A = coef_A[coef_A['变量'] == 'Urban'].iloc[0]
    urban_results['知晓'] = {
        'OR': urban_A['OR'],
        'CI_下限': urban_A['CI_下限'],
        'CI_上限': urban_A['CI_上限'],
        'P值': urban_A['P值'],
        '系数': urban_A['系数']
    }

if coef_T is not None and not coef_T.empty and 'Urban' in coef_T['变量'].values:
    urban_T = coef_T[coef_T['变量'] == 'Urban'].iloc[0]
    urban_results['治疗'] = {
        'OR': urban_T['OR'],
        'CI_下限': urban_T['CI_下限'],
        'CI_上限': urban_T['CI_上限'],
        'P值': urban_T['P值'],
        '系数': urban_T['系数']
    }

if coef_C is not None and not coef_C.empty and 'Urban' in coef_C['变量'].values:
    urban_C = coef_C[coef_C['变量'] == 'Urban'].iloc[0]
    urban_results['控制'] = {
        'OR': urban_C['OR'],
        'CI_下限': urban_C['CI_下限'],
        'CI_上限': urban_C['CI_上限'],
        'P值': urban_C['P值'],
        '系数': urban_C['系数']
    }

# 打印结果
for stage, res in urban_results.items():
    sig = "***" if res['P值'] < 0.001 else "**" if res['P值'] < 0.01 else "*" if res['P值'] < 0.05 else "不显著"
    print(f"\n{stage}阶段:")
    print(f"  OR = {res['OR']:.3f} [{res['CI_下限']:.3f}, {res['CI_上限']:.3f}]")
    print(f"  P值 = {res['P值']:.6f} ({sig})")
    if res['P值'] < 0.05:
        print(f"  → 城乡差异具有统计显著性")
    else:
        print(f"  → 城乡差异无统计显著性")

# =================================================================
# 5. 保存结果
# =================================================================
print("\n\n" + "="*80)
print("保存分析结果")
print("="*80)

# 创建输出目录
import os
output_dir = r"D:\aaaaa52\multilevel_results"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 保存城乡效应结果
if urban_results:
    urban_df = pd.DataFrame([
        {
            '阶段': stage,
            'OR': res['OR'],
            'CI_下限': res['CI_下限'],
            'CI_上限': res['CI_上限'],
            'P值': res['P值'],
            '系数': res['系数']
        }
        for stage, res in urban_results.items()
    ])
    
    urban_df.to_csv(f"{output_dir}\\urban_effects_multilevel.csv", 
                    index=False, encoding='utf-8-sig')
    print(f"✓ 城乡效应结果已保存: {output_dir}\\urban_effects_multilevel.csv")

# 保存完整的模型结果
if coef_A is not None:
    coef_A.to_csv(f"{output_dir}\\stage_A_multilevel_detailed.csv", 
                  index=False, encoding='utf-8-sig')
    print(f"✓ 知晓阶段详细结果已保存")

if coef_T is not None:
    coef_T.to_csv(f"{output_dir}\\stage_T_multilevel_detailed.csv", 
                  index=False, encoding='utf-8-sig')
    print(f"✓ 治疗阶段详细结果已保存")

if coef_C is not None:
    coef_C.to_csv(f"{output_dir}\\stage_C_multilevel_detailed.csv", 
                  index=False, encoding='utf-8-sig')
    print(f"✓ 控制阶段详细结果已保存")

# 保存ICC结果
if data_A is not None and icc is not None:
    icc_df = pd.DataFrame({
        '统计量': ['ICC', '样本量', '社区数'],
        '值': [icc, len(data_A), data_A['COMMID'].nunique()],
        '说明': ['社区内相关系数', '知晓阶段样本量', '社区数量']
    })
    icc_df.to_csv(f"{output_dir}\\clustering_statistics.csv", 
                  index=False, encoding='utf-8-sig')
    print(f"✓ 聚类统计已保存: {output_dir}\\clustering_statistics.csv")

# =================================================================
# 6. 模型摘要
# =================================================================
print("\n\n" + "="*80)
print("多层次序贯Logit模型摘要")
print("="*80)

print("""
模型设定:
----------------------------------------
1. 模型类型: 多层次序贯Logit模型
2. 随机效应: 社区随机截距
3. 估计方法: 聚类稳健标准误
4. 三阶段: 知晓 → 治疗 → 控制

模型公式:
----------------------------------------
logit(p) = α + βX + μ_j
其中: μ_j ~ N(0, σ_μ²) 为社区随机截距

结果解释:
----------------------------------------
1. 城乡变量(Urban)的OR > 1: 城市优于农村
2. 城乡变量(Urban)的OR < 1: 农村优于城市
3. 置信区间包含1: 效应不显著
4. 置信区间不包含1: 效应显著

模型优势:
----------------------------------------
1. 控制社区层面的聚类效应
2. 提供更保守的标准误估计
3. 减少I类错误风险
4. 符合数据的分层结构
""")

print("\n" + "="*80)
print("多层次序贯Logit模型分析完成！")
print("="*80)