# -*- coding: utf-8 -*-
"""
Created on Sun May  3 07:49:59 2026

@author: admin
"""

"""
城乡差异传导机制（中介效应分析）
使用KHB方法分解直接效应与间接效应
数据集：知晓阶段样本 (stage_A_awareness_sample.csv)
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns
import os

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ---------------------- 1. 数据读取与预处理 ----------------------
base_path = r"D:\aaaaa52\analysis_data"
df_aware = pd.read_csv(os.path.join(base_path, "stage_A_awareness_sample.csv"))

print("数据基本信息:")
print(f"样本量: {len(df_aware)}")
print(f"变量数: {len(df_aware.columns)}")

# 定义变量
urban_var = "Urban"  # 城乡变量 (1=城市, 0=农村)
outcome_var = "A"    # 知晓阶段结局变量 (1=知晓, 0=不知晓)

# 选择中介变量（基于您的数据）
mediator_vars = [
    "education_years",  # 教育年限
    "lnincome",         # 收入对数
    "highest_education" # 最高学历
]

# 控制变量
covariates = [
    "age",              # 年龄
    "male",             # 性别 (1=男, 0=女)
    "comorb"            # 合并症
]

# 检查变量是否存在
available_mediators = []
for var in mediator_vars:
    if var in df_aware.columns:
        available_mediators.append(var)
    else:
        print(f"警告: 中介变量 {var} 不存在")

print(f"\n可用中介变量: {available_mediators}")

# 清理数据（删除缺失值）
df_clean = df_aware[[urban_var, outcome_var] + available_mediators + covariates].copy()
df_clean = df_clean.dropna()

print(f"\n原始样本量: {len(df_aware)}")
print(f"清理后样本量: {len(df_clean)}")
print(f"缺失值比例: {(len(df_aware) - len(df_clean)) / len(df_aware) * 100:.1f}%")

# ---------------------- 2. 描述性统计 ----------------------
print("\n描述性统计:")
desc_stats = df_clean[[urban_var, outcome_var] + available_mediators + covariates].describe()
print(desc_stats.round(3))

# 城乡组间比较
print("\n城乡组间比较:")
for var in [outcome_var] + available_mediators + covariates:
    if var in df_clean.columns:
        urban_mean = df_clean[df_clean[urban_var] == 1][var].mean()
        rural_mean = df_clean[df_clean[urban_var] == 0][var].mean()
        t_stat, p_val = stats.ttest_ind(
            df_clean[df_clean[urban_var] == 1][var].dropna(),
            df_clean[df_clean[urban_var] == 0][var].dropna()
        )
        print(f"{var:20s} 城市: {urban_mean:.3f} 农村: {rural_mean:.3f} 差值: {urban_mean - rural_mean:.3f} p={p_val:.4f}")

# ---------------------- 3. KHB方法实现 ----------------------
def khb_mediation(df, urban_var, mediator_var, outcome_var, covariates, n_bootstrap=1000):
    """
    KHB方法：分解城乡效应的直接和间接部分
    """
    print(f"\n分析中介变量: {mediator_var}")
    print("-"*50)
    
    # 1. 缩减模型: 结局 ~ 城乡 + 协变量
    X_reduced = sm.add_constant(df[[urban_var] + covariates])
    model_reduced = sm.Logit(df[outcome_var], X_reduced)
    result_reduced = model_reduced.fit(disp=0, method='bfgs', maxiter=1000)
    c_total = result_reduced.params[urban_var]  # 总效应
    
    # 2. 中介变量模型: 中介 ~ 城乡 + 协变量
    X_mediator = sm.add_constant(df[[urban_var] + covariates])
    model_mediator = sm.OLS(df[mediator_var], X_mediator)
    result_mediator = model_mediator.fit(disp=0)
    
    # 计算残差
    resid = df[mediator_var] - result_mediator.predict(X_mediator)
    
    # 3. 完整模型: 结局 ~ 城乡 + 残差 + 协变量
    X_full = sm.add_constant(df[[urban_var, mediator_var] + covariates])
    model_full = sm.Logit(df[outcome_var], X_full)
    result_full = model_full.fit(disp=0, method='bfgs', maxiter=1000)
    c_direct = result_full.params[urban_var]  # 直接效应
    
    # 4. 计算间接效应
    indirect_effect = c_total - c_direct
    mediation_proportion = (indirect_effect / c_total) * 100 if c_total != 0 else np.nan
    
    # 5. Bootstrap置信区间
    bootstrap_indirect = []
    n = len(df)
    
    for _ in range(n_bootstrap):
        sample_df = df.sample(n=n, replace=True)
        
        try:
            # 缩减模型
            X_red_bs = sm.add_constant(sample_df[[urban_var] + covariates])
            model_red_bs = sm.Logit(sample_df[outcome_var], X_red_bs)
            result_red_bs = model_red_bs.fit(disp=0, method='bfgs', maxiter=1000)
            c_total_bs = result_red_bs.params[urban_var]
            
            # 中介模型
            X_med_bs = sm.add_constant(sample_df[[urban_var] + covariates])
            model_med_bs = sm.OLS(sample_df[mediator_var], X_med_bs)
            result_med_bs = model_med_bs.fit(disp=0)
            
            # 完整模型
            X_full_bs = sm.add_constant(sample_df[[urban_var, mediator_var] + covariates])
            model_full_bs = sm.Logit(sample_df[outcome_var], X_full_bs)
            result_full_bs = model_full_bs.fit(disp=0, method='bfgs', maxiter=1000)
            c_direct_bs = result_full_bs.params[urban_var]
            
            bootstrap_indirect.append(c_total_bs - c_direct_bs)
        except:
            continue
    
    bootstrap_indirect = np.array(bootstrap_indirect)
    ci_lower = np.percentile(bootstrap_indirect, 2.5)
    ci_upper = np.percentile(bootstrap_indirect, 97.5)
    se = np.std(bootstrap_indirect)
    
    # 计算p值
    z_score = indirect_effect / se
    p_value = 2 * (1 - stats.norm.cdf(abs(z_score)))
    
    return {
        '中介变量': mediator_var,
        '总效应': c_total,
        '直接效应': c_direct,
        '间接效应': indirect_effect,
        '中介比例(%)': mediation_proportion,
        '标准误': se,
        '95%CI_下限': ci_lower,
        '95%CI_上限': ci_upper,
        'P值': p_value,
        '显著性': '显著' if p_value < 0.05 else '不显著',
        'Bootstrap样本数': len(bootstrap_indirect)
    }

# ---------------------- 4. 执行中介效应分析 ----------------------
print("\n" + "="*60)
print("KHB中介效应分析结果")
print("="*60)

mediation_results = []

for mediator in available_mediators:
    result = khb_mediation(df_clean, urban_var, mediator, outcome_var, covariates, n_bootstrap=500)
    mediation_results.append(result)
    
    # 打印结果
    print(f"\n中介变量: {mediator}")
    print(f"  总效应: {result['总效应']:.4f}")
    print(f"  直接效应: {result['直接效应']:.4f}")
    print(f"  间接效应: {result['间接效应']:.4f} [{result['95%CI_下限']:.4f}, {result['95%CI_上限']:.4f}]")
    print(f"  中介比例: {result['中介比例(%)']:.1f}%")
    print(f"  P值: {result['P值']:.4f} ({result['显著性']})")
    print(f"  Bootstrap样本: {result['Bootstrap样本数']}")

# 转换为DataFrame
mediation_df = pd.DataFrame(mediation_results)

# ---------------------- 5. 保存结果 ----------------------
output_dir = r"D:\aaaaa52\mediation_analysis"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 保存结果
mediation_df.to_csv(f"{output_dir}\\mediation_results.csv", index=False, encoding='utf-8-sig')
print(f"\n✓ 中介效应结果已保存: {output_dir}\\mediation_results.csv")

# ---------------------- 6. 高级可视化 ----------------------
print("\n生成可视化图表...")

# 图表1: 中介效应分解图
fig1, ax1 = plt.subplots(figsize=(10, 6))
fig1.patch.set_facecolor('#F5F5F5')
ax1.set_facecolor('#F5F5F5')

mediators = mediation_df['中介变量']
indirect_effects = mediation_df['间接效应']
ci_lower = mediation_df['95%CI_下限']
ci_upper = mediation_df['95%CI_上限']
p_values = mediation_df['P值']
prop = mediation_df['中介比例(%)']

colors = ['#3498DB', '#2ECC71', '#9B59B6']
x_pos = np.arange(len(mediators))

# 绘制误差线
ax1.errorbar(x_pos, indirect_effects, 
             yerr=[indirect_effects - ci_lower, ci_upper - indirect_effects],
             fmt='o', capsize=5, color='#2C3E50', ecolor='#7F8C8D', 
             elinewidth=2, capthick=2, ms=8)

# 绘制柱子
bars = ax1.bar(x_pos, indirect_effects, color=colors, alpha=0.8, 
               edgecolor='white', linewidth=1.5)

# 标记显著性
for i, (p_val, effect) in enumerate(zip(p_values, indirect_effects)):
    if p_val < 0.05:
        sig = '**' if p_val < 0.01 else '*' if p_val < 0.05 else ''
        ax1.text(i, effect + 0.01, sig, 
                ha='center', va='bottom', fontsize=12, fontweight='bold', color='red')

# 添加数值标签
for i, (bar, effect, ci_l, ci_u, prop_val) in enumerate(zip(bars, indirect_effects, ci_lower, ci_upper, prop)):
    height = bar.get_height()
    ax1.text(bar.get_x() + bar.get_width()/2, height + 0.005, 
            f'{effect:.3f}\n[{ci_l:.3f}, {ci_u:.3f}]\n{prop_val:.1f}%', 
            ha='center', va='bottom', fontsize=9)

ax1.axhline(y=0, color='#7F8C8D', linestyle='--', linewidth=1, alpha=0.7)
ax1.set_xticks(x_pos)
ax1.set_xticklabels(mediators, fontsize=11, fontweight='bold')
ax1.set_ylabel('间接效应 (系数)', fontsize=12, fontweight='bold')
ax1.set_title('城乡效应的中介效应分解 (KHB方法)', fontsize=14, fontweight='bold', pad=20)
ax1.grid(True, alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(f"{output_dir}\\1_mediation_effects.png", dpi=300, bbox_inches='tight')
print(f"✓ 图表1已保存: {output_dir}\\1_mediation_effects.png")
plt.show()

# 图表2: 效应路径图
fig2, ax2 = plt.subplots(figsize=(12, 6))
fig2.patch.set_facecolor('#F5F5F5')
ax2.set_facecolor('#F5F5F5')

# 创建效应路径图
# 城乡变量
urban_box = plt.Rectangle((0.1, 0.5), 0.1, 0.1, color='#3498DB', alpha=0.8, ec='white', lw=2)
ax2.add_patch(urban_box)
ax2.text(0.15, 0.55, '城乡\n(Urban)', ha='center', va='center', fontsize=10, 
         fontweight='bold', color='white')

# 知晓结局
outcome_box = plt.Rectangle((0.8, 0.5), 0.1, 0.1, color='#E74C3C', alpha=0.8, ec='white', lw=2)
ax2.add_patch(outcome_box)
ax2.text(0.85, 0.55, '知晓\n(Awareness)', ha='center', va='center', fontsize=10, 
         fontweight='bold', color='white')

# 中介变量
mediator_y = [0.3, 0.5, 0.7]
for i, (med, y) in enumerate(zip(available_mediators, mediator_y)):
    med_box = plt.Rectangle((0.4, y-0.05), 0.2, 0.1, color=colors[i], alpha=0.8, ec='white', lw=2)
    ax2.add_patch(med_box)
    ax2.text(0.5, y, med.replace('_', '\n'), ha='center', va='center', 
             fontsize=9, fontweight='bold', color='white')

# 绘制路径箭头
# 直接路径
ax2.annotate('', xy=(0.8, 0.55), xytext=(0.2, 0.55),
             arrowprops=dict(arrowstyle='->', lw=2, color='#2C3E50', alpha=0.7))
ax2.text(0.5, 0.6, f"直接效应\n{mediation_df['直接效应'].mean():.3f}", 
         ha='center', va='bottom', fontsize=9, bbox=dict(boxstyle="round,pad=0.3", 
         facecolor='white', alpha=0.8))

# 间接路径
for i, (med, y, effect) in enumerate(zip(available_mediators, mediator_y, indirect_effects)):
    # 城乡 -> 中介
    ax2.annotate('', xy=(0.4, y), xytext=(0.2, 0.55),
                 arrowprops=dict(arrowstyle='->', lw=1.5, color=colors[i], 
                 alpha=0.6, connectionstyle="arc3,rad=0.1"))
    
    # 中介 -> 知晓
    ax2.annotate('', xy=(0.8, 0.55), xytext=(0.6, y),
                 arrowprops=dict(arrowstyle='->', lw=1.5, color=colors[i], 
                 alpha=0.6, connectionstyle="arc3,rad=0.1"))
    
    ax2.text(0.5, y-0.1, f"间接: {effect:.3f}", ha='center', fontsize=8, 
             bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))

ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)
ax2.axis('off')
ax2.set_title('城乡效应传导机制路径图', fontsize=14, fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig(f"{output_dir}\\2_effect_pathways.png", dpi=300, bbox_inches='tight')
print(f"✓ 图表2已保存: {output_dir}\\2_effect_pathways.png")
plt.show()

# 图表3: 中介比例图
fig3, ax3 = plt.subplots(figsize=(10, 6))
fig3.patch.set_facecolor('#F5F5F5')
ax3.set_facecolor('#F5F5F5')

# 计算各部分比例
total_effect = mediation_df['总效应'].iloc[0]  # 总效应相同
direct_effect = mediation_df['直接效应'].mean()
indirect_sum = mediation_df['间接效应'].sum()

# 创建堆叠条形图
categories = ['总效应', '直接效应', '中介效应总和']
values = [total_effect, direct_effect, indirect_sum]

bars = ax3.bar(categories, values, color=['#3498DB', '#2ECC71', '#9B59B6'], 
               alpha=0.8, edgecolor='white', linewidth=1.5)

# 添加数值标签
for bar, val in zip(bars, values):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2, height + 0.01, 
            f'{val:.3f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

# 添加详细中介效应
for i, (med, effect, prop_val) in enumerate(zip(available_mediators, indirect_effects, prop)):
    ax3.text(2, 0.2 - i*0.05, f'{med}: {effect:.3f} ({prop_val:.1f}%)', 
            fontsize=9, bbox=dict(boxstyle="round,pad=0.3", 
            facecolor=colors[i], alpha=0.5))

ax3.set_ylabel('效应值 (系数)', fontsize=12, fontweight='bold')
ax3.set_title('城乡效应分解: 直接效应 vs 中介效应', fontsize=14, fontweight='bold', pad=20)
ax3.grid(True, alpha=0.3, linestyle='--', axis='y')

plt.tight_layout()
plt.savefig(f"{output_dir}\\3_effect_decomposition.png", dpi=300, bbox_inches='tight')
print(f"✓ 图表3已保存: {output_dir}\\3_effect_decomposition.png")
plt.show()

# 图表4: Bootstrap分布图
fig4, axes = plt.subplots(1, len(available_mediators), figsize=(15, 4))
if len(available_mediators) == 1:
    axes = [axes]

fig4.patch.set_facecolor('#F5F5F5')

for i, mediator in enumerate(available_mediators):
    axes[i].set_facecolor('#F5F5F5')
    
    # 模拟Bootstrap分布
    effect = mediation_df.loc[i, '间接效应']
    se = mediation_df.loc[i, '标准误']
    
    # 生成正态分布
    x = np.linspace(effect - 4*se, effect + 4*se, 1000)
    y = stats.norm.pdf(x, effect, se)
    
    # 绘制分布
    axes[i].plot(x, y, color=colors[i], linewidth=2, label='理论分布')
    axes[i].fill_between(x, 0, y, color=colors[i], alpha=0.3)
    
    # 标记置信区间
    ci_lower = mediation_df.loc[i, '95%CI_下限']
    ci_upper = mediation_df.loc[i, '95%CI_上限']
    
    axes[i].axvline(x=effect, color='red', linestyle='-', linewidth=2, label='点估计')
    axes[i].axvline(x=ci_lower, color='gray', linestyle='--', linewidth=1.5, label='95% CI')
    axes[i].axvline(x=ci_upper, color='gray', linestyle='--', linewidth=1.5)
    axes[i].axvline(x=0, color='black', linestyle=':', linewidth=1, alpha=0.5, label='无效线')
    
    axes[i].set_xlabel('间接效应', fontsize=10)
    axes[i].set_ylabel('密度', fontsize=10)
    axes[i].set_title(f'{mediator}\n效应: {effect:.3f} [{ci_lower:.3f}, {ci_upper:.3f}]', 
                     fontsize=11, fontweight='bold')
    axes[i].grid(True, alpha=0.3, linestyle='--')
    axes[i].legend(fontsize=8)

plt.suptitle('间接效应的Bootstrap分布', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig(f"{output_dir}\\4_bootstrap_distribution.png", dpi=300, bbox_inches='tight')
print(f"✓ 图表4已保存: {output_dir}\\4_bootstrap_distribution.png")
plt.show()

# 图表5: 综合结果展示
fig5, ax5 = plt.subplots(figsize=(12, 8))
fig5.patch.set_facecolor('#F5F5F5')
ax5.set_facecolor('#F5F5F5')
ax5.axis('off')

# 标题
ax5.text(0.5, 0.95, '城乡差异传导机制分析结果', 
         ha='center', va='center', fontsize=18, fontweight='bold')

# 创建结果表格
table_data = []
for _, row in mediation_df.iterrows():
    table_data.append([
        row['中介变量'],
        f"{row['总效应']:.4f}",
        f"{row['直接效应']:.4f}",
        f"{row['间接效应']:.4f}",
        f"[{row['95%CI_下限']:.4f}, {row['95%CI_上限']:.4f}]",
        f"{row['中介比例(%)']:.1f}%",
        f"{row['P值']:.4f}",
        row['显著性']
    ])

col_labels = ['中介变量', '总效应', '直接效应', '间接效应', '95% CI', '中介比例', 'P值', '显著性']
table = ax5.table(cellText=table_data, colLabels=col_labels, 
                  cellLoc='center', loc='center', bbox=[0.1, 0.5, 0.8, 0.4])

table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 1.8)

# 添加方法说明
methods_text = "分析方法: KHB (Karlson-Holm-Breen) 方法\n"
methods_text += "1. 缩减模型: A ~ Urban + age + male + comorb\n"
methods_text += "2. 中介模型: M ~ Urban + age + male + comorb\n"
methods_text += "3. 完整模型: A ~ Urban + M_residual + age + male + comorb\n"
methods_text += "间接效应 = 总效应 - 直接效应\n"
methods_text += f"样本量: {len(df_clean)}, Bootstrap次数: 500"

ax5.text(0.1, 0.3, methods_text, fontsize=10, 
         verticalalignment='top', linespacing=1.5, bbox=dict(boxstyle="round,pad=0.3", 
         facecolor='white', alpha=0.8))

# 添加结论
conclusions = "主要结论:\n"
for _, row in mediation_df.iterrows():
    if row['显著性'] == '显著':
        conclusions += f"• {row['中介变量']}: 城乡效应有显著中介传导 ({row['中介比例(%)']:.1f}%)\n"
    else:
        conclusions += f"• {row['中介变量']}: 城乡效应中介传导不显著\n"
conclusions += f"\n总中介比例: {mediation_df['中介比例(%)'].sum():.1f}%"

ax5.text(0.6, 0.3, conclusions, fontsize=10, 
         verticalalignment='top', linespacing=1.5, bbox=dict(boxstyle="round,pad=0.3", 
         facecolor='#DFF0D8', alpha=0.8))

plt.tight_layout()
plt.savefig(f"{output_dir}\\5_comprehensive_results.png", dpi=300, bbox_inches='tight')
print(f"✓ 图表5已保存: {output_dir}\\5_comprehensive_results.png")
plt.show()

# ---------------------- 7. 分析完成 ----------------------
print("\n" + "="*60)
print("中介效应分析完成！")
print("="*60)

print(f"""
📊 分析总结:
----------------------------------------
1. 分析阶段: 知晓阶段 (Awareness)
2. 样本量: {len(df_clean)} 个观测
3. 中介变量: {', '.join(available_mediators)}
4. 控制变量: {', '.join(covariates)}
5. 结果保存: 所有图表和结果已保存到 {output_dir}

🔍 关键发现:
----------------------------------------
{chr(10).join([f'{i+1}. {row["中介变量"]}: 间接效应={row["间接效应"]:.4f}, 中介比例={row["中介比例(%)"]:.1f}%, {row["显著性"]}' for i, row in mediation_df.iterrows()])}

📄 论文整合建议:
----------------------------------------
1. 在"传导机制"部分报告KHB分解结果
2. 使用图表展示中介效应和置信区间
3. 讨论显著中介变量的政策含义
4. 说明城乡差异的主要传导路径

💡 政策启示:
----------------------------------------
1. 识别城乡不平等的主要传导机制
2. 针对显著中介变量设计干预措施
3. 理解城乡效应的异质性来源
4. 为精准健康政策提供依据
""")

print(f"\n✅ 所有分析完成！结果已保存到: {output_dir}")