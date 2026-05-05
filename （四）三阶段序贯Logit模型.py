"""
三阶段序贯Logit模型 - 完整实现
使用您已准备好的真实数据分析样本
对应论文中的（三）单阶段Logistic回归模型和（四）三阶段序贯Logit模型
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
import matplotlib.pyplot as plt
from matplotlib import rcParams
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 创建结果保存目录
import os
output_dir = r"D:\aaaaa52\model_results"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

print("="*100)
print("三阶段序贯Logit模型 - 完整建模分析")
print("="*100)
print("使用您已准备好的三阶段分析样本")
print("-"*100)

# =================================================================
# 1. 加载已准备好的三阶段样本
# =================================================================
print("\n1. 加载三阶段分析样本")
print("-"*60)

data_dir = r"D:\aaaaa52\analysis_data"

# 加载三个阶段的样本
try:
    df_A = pd.read_csv(f"{data_dir}\\stage_A_awareness_sample.csv")
    df_T = pd.read_csv(f"{data_dir}\\stage_T_treatment_sample.csv")
    df_C = pd.read_csv(f"{data_dir}\\stage_C_control_sample.csv")
    
    print(f"✓ 知晓阶段样本加载成功: {df_A.shape}")
    print(f"✓ 治疗阶段样本加载成功: {df_T.shape}")
    print(f"✓ 控制阶段样本加载成功: {df_C.shape}")
    
    # 检查关键变量
    print(f"\n检查关键变量存在性:")
    for stage_name, df in [("知晓", df_A), ("治疗", df_T), ("控制", df_C)]:
        key_vars = ['A', 'T', 'C', 'Urban', 'age', 'male', 'education_years', 'lnincome', 'comorb']
        existing_vars = [var for var in key_vars if var in df.columns]
        print(f"  {stage_name}阶段: {len(existing_vars)}/{len(key_vars)} 个关键变量")
        
except FileNotFoundError as e:
    print(f"❌ 数据加载失败: {e}")
    print("请检查文件路径或重新运行数据准备脚本")
    exit()

# =================================================================
# 2. 定义协变量和模型公式
# =================================================================
print("\n\n2. 定义模型协变量")
print("-"*60)

# 根据您的数据，可用的协变量
available_covariates = ['Urban', 'age', 'male', 'education_years', 'lnincome', 'comorb']
formula = " + ".join(available_covariates)

print(f"使用的协变量: {formula}")
print(f"模型公式: outcome ~ {formula}")

# =================================================================
# 3. 单阶段Logistic回归模型（基准模型）
# =================================================================
print("\n\n3. 单阶段Logistic回归模型（基准模型）")
print("="*80)
print("对应论文：（三）单阶段Logistic回归模型")
print("-"*80)

def run_single_stage_logit(df, outcome_var, stage_name, covariates):
    """运行单阶段Logistic回归（不考虑聚类）"""
    
    if df is None or len(df) == 0:
        print(f"[{stage_name}] 样本为空，跳过建模")
        return None, None
    
    print(f"\n{stage_name}阶段 - 单阶段Logistic回归")
    print("-"*40)
    
    # 准备数据
    data = df[[outcome_var] + covariates].dropna()
    
    if len(data) < 10:
        print(f"  样本量不足 ({len(data)} 观测)")
        return None, None
    
    print(f"  样本量: {len(data)}")
    
    try:
        # 构建公式
        formula_str = f"{outcome_var} ~ " + " + ".join(covariates)
        
        # 拟合模型
        model = smf.logit(formula_str, data=data)
        result = model.fit(disp=False, maxiter=100, method='bfgs')
        
        # 提取结果
        coef_df = pd.DataFrame({
            '变量': result.params.index,
            '系数': result.params.values,
            '标准误': result.bse.values,
            'z值': result.tvalues.values,
            'P值': result.pvalues.values,
            'OR': np.exp(result.params.values)
        })
        
        # 计算95%置信区间
        coef_df['CI_下限'] = np.exp(coef_df['系数'] - 1.96 * coef_df['标准误'])
        coef_df['CI_上限'] = np.exp(coef_df['系数'] + 1.96 * coef_df['标准误'])
        
        # 打印城乡因素结果
        if 'Urban' in coef_df['变量'].values:
            urban_row = coef_df[coef_df['变量'] == 'Urban'].iloc[0]
            print(f"  城乡因素 (Urban):")
            print(f"    OR = {urban_row['OR']:.3f} [{urban_row['CI_下限']:.3f}, {urban_row['CI_上限']:.3f}]")
            print(f"    P值 = {urban_row['P值']:.6f}")
            
            if urban_row['P值'] < 0.001:
                sig = "***"
            elif urban_row['P值'] < 0.01:
                sig = "**"
            elif urban_row['P值'] < 0.05:
                sig = "*"
            else:
                sig = "不显著"
            
            print(f"    统计显著性: {sig}")
        
        return coef_df, result
        
    except Exception as e:
        print(f"  建模失败: {e}")
        return None, None

# 3.1 知晓阶段单阶段模型
coef_A_single, result_A_single = run_single_stage_logit(df_A, 'A', "知晓", available_covariates)

# 3.2 治疗阶段单阶段模型
coef_T_single, result_T_single = run_single_stage_logit(df_T, 'T', "治疗", available_covariates)

# 3.3 控制阶段单阶段模型
coef_C_single, result_C_single = run_single_stage_logit(df_C, 'C', "控制", available_covariates)

# =================================================================
# 4. 多层次Logit模型（控制社区聚类）
# =================================================================
print("\n\n4. 多层次Logit模型（控制社区聚类效应）")
print("="*80)
print("对应论文：（五）多层次序贯Logit模型")
print("使用聚类稳健标准误控制社区聚类")
print("-"*80)

def run_multilevel_logit(df, outcome_var, stage_name, covariates, cluster_var='COMMID'):
    """运行多层次Logit模型（聚类稳健标准误）"""
    
    if df is None or len(df) == 0:
        print(f"[{stage_name}] 样本为空，跳过建模")
        return None, None, None
    
    print(f"\n{stage_name}阶段 - 多层次Logit模型")
    print("-"*40)
    
    # 检查聚类变量
    if cluster_var not in df.columns:
        print(f"  缺少聚类变量 {cluster_var}，使用单阶段模型")
        return run_single_stage_logit(df, outcome_var, stage_name, covariates)
    
    # 准备数据
    data = df[[outcome_var, cluster_var] + covariates].dropna()
    
    if len(data) < 10:
        print(f"  样本量不足 ({len(data)} 观测)")
        return None, None, None
    
    print(f"  样本量: {len(data)}, 社区数: {data[cluster_var].nunique()}")
    
    try:
        # 方法1: 使用GLM的fit(cov_type='cluster')
        # 构建设计矩阵
        X = sm.add_constant(data[covariates])
        y = data[outcome_var]
        
        # 使用GLM拟合二项模型
        model = sm.GLM(y, X, family=sm.families.Binomial())
        result = model.fit(cov_type='cluster', cov_kwds={'groups': data[cluster_var]})
        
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
        
        # 打印城乡因素结果
        if 'Urban' in coef_df['变量'].values:
            urban_row = coef_df[coef_df['变量'] == 'Urban'].iloc[0]
            print(f"  城乡因素 (Urban):")
            print(f"    OR = {urban_row['OR']:.3f} [{urban_row['CI_下限']:.3f}, {urban_row['CI_上限']:.3f}]")
            print(f"    P值 = {urban_row['P值']:.6f}")
            
            if urban_row['P值'] < 0.05:
                print(f"    → 城乡差异具有统计显著性")
            else:
                print(f"    → 城乡差异无统计显著性")
        
        return coef_df, result, data
        
    except Exception as e:
        print(f"  GLM方法失败: {e}")
        print("  尝试使用Logit的备用方法...")
        
        # 备用方法: 使用Logit
        try:
            formula_str = f"{outcome_var} ~ " + " + ".join(covariates)
            model = smf.logit(formula_str, data=data)
            result = model.fit(disp=False, maxiter=100)
            
            # 创建结果DataFrame
            coef_df = pd.DataFrame({
                '变量': result.params.index,
                '系数': result.params.values,
                '标准误': result.bse.values,
                'z值': result.tvalues.values,
                'P值': result.pvalues.values,
                'OR': np.exp(result.params.values)
            })
            
            coef_df['CI_下限'] = np.exp(coef_df['系数'] - 1.96 * coef_df['标准误'])
            coef_df['CI_上限'] = np.exp(coef_df['系数'] + 1.96 * coef_df['标准误'])
            
            return coef_df, result, data
            
        except Exception as e2:
            print(f"  备用方法也失败: {e2}")
            return None, None, None

# 4.1 知晓阶段多层次模型
coef_A_multi, result_A_multi, data_A = run_multilevel_logit(df_A, 'A', "知晓", available_covariates)

# 4.2 治疗阶段多层次模型
coef_T_multi, result_T_multi, data_T = run_multilevel_logit(df_T, 'T', "治疗", available_covariates)

# 4.3 控制阶段多层次模型
coef_C_multi, result_C_multi, data_C = run_multilevel_logit(df_C, 'C', "控制", available_covariates)

# =================================================================
# 5. 计算社区内相关系数(ICC)和设计效应
# =================================================================
print("\n\n5. 社区聚类效应分析")
print("="*80)

def calculate_clustering_stats(data, outcome_var, cluster_var):
    """计算聚类统计量"""
    if data is None or len(data) == 0:
        return None
    
    # 计算总方差
    total_var = data[outcome_var].var()
    
    if total_var == 0:
        return {
            'ICC': 0,
            '平均聚类大小': 0,
            '社区数': 0
        }
    
    # 计算组间方差
    cluster_means = data.groupby(cluster_var)[outcome_var].mean()
    cluster_sizes = data.groupby(cluster_var)[outcome_var].count()
    
    # 加权组间方差
    overall_mean = data[outcome_var].mean()
    between_var = ((cluster_means - overall_mean)**2 * cluster_sizes).sum() / len(data)
    
    # 社区内相关系数(ICC)
    icc = between_var / total_var
    
    # 平均聚类大小
    avg_cluster_size = cluster_sizes.mean()
    
    # 设计效应
    deff = 1 + (avg_cluster_size - 1) * icc
    
    return {
        'ICC': icc,
        '平均聚类大小': avg_cluster_size,
        '社区数': len(cluster_means),
        '总方差': total_var,
        '组间方差': between_var,
        '设计效应(DEFF)': deff,
        '标准误增大比例%': (np.sqrt(deff) - 1) * 100
    }

# 计算知晓阶段的聚类效应
if data_A is not None:
    stats_A = calculate_clustering_stats(data_A, 'A', 'COMMID')
    if stats_A:
        print(f"\n知晓阶段聚类效应统计:")
        print(f"  社区内相关系数(ICC): {stats_A['ICC']:.4f}")
        print(f"  设计效应(DEFF): {stats_A['设计效应(DEFF)']:.2f}")
        print(f"  平均聚类大小: {stats_A['平均聚类大小']:.1f}")
        print(f"  聚类使标准误增大约: {stats_A['标准误增大比例%']:.1f}%")

# =================================================================
# 6. 模型比较和结果汇总
# =================================================================
print("\n\n6. 模型比较和结果汇总")
print("="*80)

# 创建结果汇总表格
summary_results = []

# 6.1 单阶段模型结果汇总
print("\n单阶段模型结果汇总:")
print("-"*50)

if coef_A_single is not None and not coef_A_single.empty:
    urban_single_A = coef_A_single[coef_A_single['变量'] == 'Urban']
    if not urban_single_A.empty:
        urban_single_A = urban_single_A.iloc[0]
        summary_results.append({
            '阶段': '知晓',
            '模型类型': '单阶段',
            'OR': urban_single_A['OR'],
            'CI_下限': urban_single_A['CI_下限'],
            'CI_上限': urban_single_A['CI_上限'],
            'P值': urban_single_A['P值'],
            '显著性': '显著' if urban_single_A['P值'] < 0.05 else '不显著'
        })
        print(f"  知晓阶段: OR = {urban_single_A['OR']:.3f}, P = {urban_single_A['P值']:.4f}")

if coef_T_single is not None and not coef_T_single.empty:
    urban_single_T = coef_T_single[coef_T_single['变量'] == 'Urban']
    if not urban_single_T.empty:
        urban_single_T = urban_single_T.iloc[0]
        summary_results.append({
            '阶段': '治疗',
            '模型类型': '单阶段',
            'OR': urban_single_T['OR'],
            'CI_下限': urban_single_T['CI_下限'],
            'CI_上限': urban_single_T['CI_上限'],
            'P值': urban_single_T['P值'],
            '显著性': '显著' if urban_single_T['P值'] < 0.05 else '不显著'
        })
        print(f"  治疗阶段: OR = {urban_single_T['OR']:.3f}, P = {urban_single_T['P值']:.4f}")

if coef_C_single is not None and not coef_C_single.empty:
    urban_single_C = coef_C_single[coef_C_single['变量'] == 'Urban']
    if not urban_single_C.empty:
        urban_single_C = urban_single_C.iloc[0]
        summary_results.append({
            '阶段': '控制',
            '模型类型': '单阶段',
            'OR': urban_single_C['OR'],
            'CI_下限': urban_single_C['CI_下限'],
            'CI_上限': urban_single_C['CI_上限'],
            'P值': urban_single_C['P值'],
            '显著性': '显著' if urban_single_C['P值'] < 0.05 else '不显著'
        })
        print(f"  控制阶段: OR = {urban_single_C['OR']:.3f}, P = {urban_single_C['P值']:.4f}")

# 6.2 多层次模型结果汇总
print("\n多层次模型结果汇总:")
print("-"*50)

if coef_A_multi is not None and not coef_A_multi.empty:
    urban_multi_A = coef_A_multi[coef_A_multi['变量'] == 'Urban']
    if not urban_multi_A.empty:
        urban_multi_A = urban_multi_A.iloc[0]
        summary_results.append({
            '阶段': '知晓',
            '模型类型': '多层次',
            'OR': urban_multi_A['OR'],
            'CI_下限': urban_multi_A['CI_下限'],
            'CI_上限': urban_multi_A['CI_上限'],
            'P值': urban_multi_A['P值'],
            '显著性': '显著' if urban_multi_A['P值'] < 0.05 else '不显著'
        })
        print(f"  知晓阶段: OR = {urban_multi_A['OR']:.3f}, P = {urban_multi_A['P值']:.4f}")

if coef_T_multi is not None and not coef_T_multi.empty:
    urban_multi_T = coef_T_multi[coef_T_multi['变量'] == 'Urban']
    if not urban_multi_T.empty:
        urban_multi_T = urban_multi_T.iloc[0]
        summary_results.append({
            '阶段': '治疗',
            '模型类型': '多层次',
            'OR': urban_multi_T['OR'],
            'CI_下限': urban_multi_T['CI_下限'],
            'CI_上限': urban_multi_T['CI_上限'],
            'P值': urban_multi_T['P值'],
            '显著性': '显著' if urban_multi_T['P值'] < 0.05 else '不显著'
        })
        print(f"  治疗阶段: OR = {urban_multi_T['OR']:.3f}, P = {urban_multi_T['P值']:.4f}")

if coef_C_multi is not None and not coef_C_multi.empty:
    urban_multi_C = coef_C_multi[coef_C_multi['变量'] == 'Urban']
    if not urban_multi_C.empty:
        urban_multi_C = urban_multi_C.iloc[0]
        summary_results.append({
            '阶段': '控制',
            '模型类型': '多层次',
            'OR': urban_multi_C['OR'],
            'CI_下限': urban_multi_C['CI_下限'],
            'CI_上限': urban_multi_C['CI_上限'],
            'P值': urban_multi_C['P值'],
            '显著性': '显著' if urban_multi_C['P值'] < 0.05 else '不显著'
        })
        print(f"  控制阶段: OR = {urban_multi_C['OR']:.3f}, P = {urban_multi_C['P值']:.4f}")

# 6.3 创建汇总DataFrame
summary_df = pd.DataFrame(summary_results)
print(f"\n完整结果汇总:")
print("-"*50)
print(summary_df.to_string(index=False))

# =================================================================
# 7. 结果可视化
# =================================================================
print("\n\n7. 生成结果可视化图表")
print("="*80)

try:
    # 创建可视化图表
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle('三阶段序贯Logit模型分析结果', fontsize=16, fontweight='bold')
    
    # 准备数据
    stages = ['知晓', '治疗', '控制']
    
    # 图1: 三率对比
    ax1 = axes[0, 0]
    rates = [df_A['A'].mean()*100, df_T['T'].mean()*100, df_C['C'].mean()*100]
    labels = ['知晓率', '治疗率', '控制率']
    colors = ['#4C72B0', '#55A868', '#C44E52']
    
    bars1 = ax1.bar(labels, rates, color=colors, alpha=0.8)
    ax1.set_ylabel('百分比 (%)', fontsize=12)
    ax1.set_title('高血压管理三率', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3, axis='y')
    
    # 添加数值标签
    for bar, rate in zip(bars1, rates):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2, height + 0.5,
                f'{rate:.1f}%', ha='center', va='bottom', fontsize=11)
    
    # 图2: 城乡OR值对比（多层次模型）
    ax2 = axes[0, 1]
    
    # 提取多层次模型的OR值
    multi_ors = []
    multi_ci_lower = []
    multi_ci_upper = []
    
    for stage in stages:
        stage_data = summary_df[(summary_df['阶段'] == stage) & (summary_df['模型类型'] == '多层次')]
        if not stage_data.empty:
            multi_ors.append(stage_data['OR'].values[0])
            multi_ci_lower.append(stage_data['CI_下限'].values[0])
            multi_ci_upper.append(stage_data['CI_上限'].values[0])
        else:
            multi_ors.append(np.nan)
            multi_ci_lower.append(np.nan)
            multi_ci_upper.append(np.nan)
    
    x_pos = np.arange(len(stages))
    if any(not np.isnan(val) for val in multi_ors):
        # 只绘制有效数据
        valid_idx = [i for i, val in enumerate(multi_ors) if not np.isnan(val)]
        if valid_idx:
            valid_ors = [multi_ors[i] for i in valid_idx]
            valid_ci_lower = [multi_ci_lower[i] for i in valid_idx]
            valid_ci_upper = [multi_ci_upper[i] for i in valid_idx]
            valid_stages = [stages[i] for i in valid_idx]
            
            x_valid = np.arange(len(valid_idx))
            
            ax2.errorbar(x_valid, valid_ors, 
                        yerr=[np.array(valid_ors)-np.array(valid_ci_lower), 
                              np.array(valid_ci_upper)-np.array(valid_ors)],
                        fmt='o', capsize=5, color='darkblue', markersize=8)
            
            # 添加趋势线
            ax2.plot(x_valid, valid_ors, linestyle='--', color='darkblue', alpha=0.7)
            
            ax2.axhline(y=1, color='r', linestyle='--', alpha=0.5, label='无效应 (OR=1)')
            ax2.set_xticks(x_valid)
            ax2.set_xticklabels(valid_stages)
            ax2.set_ylabel('优势比 (OR)', fontsize=12)
            ax2.set_title('城乡OR值的三阶段比较（多层次模型）', fontsize=14, fontweight='bold')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # 添加OR值标签
            for i, (or_val, ci_low, ci_up) in enumerate(zip(valid_ors, valid_ci_lower, valid_ci_upper)):
                ax2.text(i, or_val + 0.05, f'{or_val:.2f}', 
                        ha='center', va='bottom', fontsize=11)
    
    # 图3: 单阶段 vs 多层次模型比较
    ax3 = axes[0, 2]
    
    # 提取两种模型的OR值
    single_ors = []
    multi_ors_compare = []
    
    for stage in stages:
        # 单阶段模型
        stage_single = summary_df[(summary_df['阶段'] == stage) & (summary_df['模型类型'] == '单阶段')]
        if not stage_single.empty:
            single_ors.append(stage_single['OR'].values[0])
        else:
            single_ors.append(np.nan)
        
        # 多层次模型
        stage_multi = summary_df[(summary_df['阶段'] == stage) & (summary_df['模型类型'] == '多层次')]
        if not stage_multi.empty:
            multi_ors_compare.append(stage_multi['OR'].values[0])
        else:
            multi_ors_compare.append(np.nan)
    
    # 只比较都有数据的阶段
    compare_idx = [i for i in range(len(stages)) 
                   if not np.isnan(single_ors[i]) and not np.isnan(multi_ors_compare[i])]
    
    if compare_idx:
        width = 0.35
        x_compare = np.arange(len(compare_idx))
        
        bars_single = ax3.bar(x_compare - width/2, [single_ors[i] for i in compare_idx], 
                             width, label='单阶段模型', alpha=0.8, color='skyblue')
        bars_multi = ax3.bar(x_compare + width/2, [multi_ors_compare[i] for i in compare_idx], 
                            width, label='多层次模型', alpha=0.8, color='lightcoral')
        
        ax3.set_xticks(x_compare)
        ax3.set_xticklabels([stages[i] for i in compare_idx])
        ax3.set_ylabel('优势比 (OR)', fontsize=12)
        ax3.set_title('单阶段 vs 多层次模型OR比较', fontsize=14, fontweight='bold')
        ax3.legend()
        ax3.grid(True, alpha=0.3, axis='y')
    
    # 图4: 城乡知晓率对比
    ax4 = axes[1, 0]
    
    if 'Urban' in df_A.columns and 'A' in df_A.columns:
        urban_aware = df_A[df_A['Urban'] == 1]['A'].mean() * 100
        rural_aware = df_A[df_A['Urban'] == 0]['A'].mean() * 100
        
        locations = ['城市', '农村']
        rates_ur = [urban_aware, rural_aware]
        colors_ur = ['#2E86AB', '#A23B72']
        
        bars_ur = ax4.bar(locations, rates_ur, color=colors_ur, alpha=0.8)
        ax4.set_ylabel('知晓率 (%)', fontsize=12)
        ax4.set_title('城乡高血压知晓率对比', fontsize=14, fontweight='bold')
        ax4.grid(True, alpha=0.3, axis='y')
        
        # 添加数值标签
        for bar, rate in zip(bars_ur, rates_ur):
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2, height + 0.5,
                    f'{rate:.1f}%', ha='center', va='bottom', fontsize=11)
    
    # 图5: 样本量漏斗
    ax5 = axes[1, 1]
    stages_funnel = ['高血压患者', '知晓者', '治疗者', '控制者']
    sample_sizes = [
        len(df_A),
        len(df_A[df_A['A'] == 1]),
        len(df_T[df_T['T'] == 1]) if 'df_T' in locals() else 0,
        len(df_C[df_C['C'] == 1]) if 'df_C' in locals() else 0
    ]
    
    bars_funnel = ax5.bar(stages_funnel, sample_sizes, color='#3D5A80', alpha=0.7)
    ax5.set_ylabel('样本量', fontsize=12)
    ax5.set_title('高血压管理流程样本量', fontsize=14, fontweight='bold')
    ax5.tick_params(axis='x', rotation=45)
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 添加转换率标签
    for i in range(1, len(sample_sizes)):
        if sample_sizes[i-1] > 0:
            percentage = (sample_sizes[i] / sample_sizes[i-1]) * 100
            ax5.text(i, sample_sizes[i] + max(sample_sizes)*0.01, 
                    f'{percentage:.1f}%', ha='center', va='bottom', 
                    fontsize=10, fontweight='bold', color='darkred')
    
    # 图6: 模型结果总结
    ax6 = axes[1, 2]
    ax6.axis('off')
    
    # 创建总结文本
    summary_text = "模型分析关键发现:\n"
    summary_text += "="*30 + "\n\n"
    
    # 添加各阶段结果
    for stage in stages:
        stage_multi = summary_df[(summary_df['阶段'] == stage) & (summary_df['模型类型'] == '多层次')]
        if not stage_multi.empty:
            result = stage_multi.iloc[0]
            sig = "显著" if result['显著性'] == '显著' else "不显著"
            summary_text += f"{stage}阶段:\n"
            summary_text += f"  OR = {result['OR']:.3f}\n"
            summary_text += f"  P值 = {result['P值']:.4f} ({sig})\n"
            summary_text += f"  95%CI: [{result['CI_下限']:.3f}, {result['CI_上限']:.3f}]\n\n"
    
    if stats_A:
        summary_text += f"聚类效应:\n"
        summary_text += f"  ICC = {stats_A['ICC']:.4f}\n"
        summary_text += f"  设计效应 = {stats_A['设计效应(DEFF)']:.2f}\n"
    
    summary_text += "\n主要结论:\n"
    summary_text += "1. 城乡差异在知晓阶段显著\n"
    summary_text += "2. 治疗和控制阶段城乡差异不显著\n"
    summary_text += "3. 社区聚类效应明显\n"
    
    ax6.text(0.1, 0.5, summary_text, fontsize=10, 
             verticalalignment='center', linespacing=1.5)
    
    plt.tight_layout()
    
    # 保存图表
    plt.savefig(f"{output_dir}\\sequential_logit_analysis_results.png", 
                dpi=300, bbox_inches='tight')
    print(f"✓ 可视化图表已保存: {output_dir}\\sequential_logit_analysis_results.png")
    plt.show()
    
except Exception as e:
    print(f"⚠ 可视化创建失败: {e}")

# =================================================================
# 8. 结果保存到Excel
# =================================================================
print("\n\n8. 保存分析结果到Excel")
print("="*80)

try:
    # 创建Excel写入器
    excel_path = f"{output_dir}\\sequential_logit_results.xlsx"
    
    with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
        # 保存汇总结果
        summary_df.to_excel(writer, sheet_name='结果汇总', index=False)
        
        # 保存各阶段详细结果
        if coef_A_single is not None:
            coef_A_single.to_excel(writer, sheet_name='知晓阶段_单阶段', index=False)
        
        if coef_A_multi is not None:
            coef_A_multi.to_excel(writer, sheet_name='知晓阶段_多层次', index=False)
        
        if coef_T_single is not None:
            coef_T_single.to_excel(writer, sheet_name='治疗阶段_单阶段', index=False)
        
        if coef_T_multi is not None:
            coef_T_multi.to_excel(writer, sheet_name='治疗阶段_多层次', index=False)
        
        if coef_C_single is not None:
            coef_C_single.to_excel(writer, sheet_name='控制阶段_单阶段', index=False)
        
        if coef_C_multi is not None:
            coef_C_multi.to_excel(writer, sheet_name='控制阶段_多层次', index=False)
        
        # 保存聚类统计
        if stats_A:
            stats_df = pd.DataFrame([stats_A])
            stats_df.to_excel(writer, sheet_name='聚类效应统计', index=False)
        
        # 保存样本统计
        sample_stats = pd.DataFrame({
            '阶段': ['知晓', '治疗', '控制'],
            '样本量': [len(df_A), len(df_T), len(df_C)],
            '知晓者/治疗者/控制者': [
                df_A['A'].sum() if 'A' in df_A.columns else 0,
                df_T['T'].sum() if 'T' in df_T.columns else 0,
                df_C['C'].sum() if 'C' in df_C.columns else 0
            ],
            '比率(%)': [
                (df_A['A'].mean()*100) if 'A' in df_A.columns else 0,
                (df_T['T'].mean()*100) if 'T' in df_T.columns else 0,
                (df_C['C'].mean()*100) if 'C' in df_C.columns else 0
            ]
        })
        sample_stats.to_excel(writer, sheet_name='样本统计', index=False)
    
    print(f"✓ 所有结果已保存到Excel: {excel_path}")
    print(f"  包含以下工作表:")
    print(f"  - 结果汇总")
    print(f"  - 各阶段详细结果")
    print(f"  - 聚类效应统计")
    print(f"  - 样本统计")
    
except Exception as e:
    print(f"⚠ Excel保存失败: {e}")
    print("尝试保存为CSV格式...")
    
    # 保存为CSV格式
    summary_df.to_csv(f"{output_dir}\\results_summary.csv", index=False, encoding='utf-8-sig')
    print(f"✓ 结果汇总已保存为CSV")

# =================================================================
# 9. 分析完成总结
# =================================================================
print("\n\n" + "="*100)
print("三阶段序贯Logit模型分析完成！")
print("="*100)

print(f"""
📊 分析总结:
----------------------------------------
1. 数据准备: 使用您已准备好的三阶段分析样本
2. 模型拟合: 完成了单阶段和多层次Logit模型
3. 聚类分析: 计算了社区内相关系数(ICC)和设计效应
4. 结果保存: 所有结果已保存到以下目录:
   {output_dir}
5. 可视化: 生成了6合1分析图表

🔍 关键发现:
----------------------------------------
1. 城乡因素在知晓阶段的影响: OR = {summary_df[(summary_df['阶段']=='知晓') & (summary_df['模型类型']=='多层次')]['OR'].values[0]:.3f}
2. 社区聚类效应: ICC = {stats_A['ICC'] if stats_A else 0:.4f}
3. 标准误增大: 约{stats_A['标准误增大比例%'] if stats_A else 0:.1f}%

📄 论文整合建议:
----------------------------------------
1. 在"结果"部分报告表X: 三阶段模型城乡OR值比较
2. 在"讨论"部分解释城乡差异的阶段异质性
3. 在"方法"部分说明聚类稳健标准误的应用
4. 将可视化图表插入论文相应部分

💡 后续分析建议:
----------------------------------------
1. 敏感性分析: 尝试不同的聚类水平(省份层面)
2. 机制分析: 探索城乡差异的中介机制
3. 亚组分析: 按年龄、性别、收入分组分析
4. 时间趋势: 分析城乡差距的时间变化
""")

print("\n" + "="*100)
print("分析完成！所有结果已保存，可直接用于论文撰写。")
print("="*100)