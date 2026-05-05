# -*- coding: utf-8 -*-
"""
Created on Sun May  3 06:13:53 2026

@author: admin
"""

"""
三阶段序贯Logit模型 - 独立分析
对应论文：（四）三阶段序贯Logit模型
只展示三阶段模型自身结果，不与单阶段模型对比
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 定义颜色方案
COLORS = {
    '浅灰蓝': '#99AABD',      # RGB(153, 170, 189)
    '米白灰': '#DCD7CD',      # RGB(220, 215, 205)
    '灰绿': '#8CA08C',        # RGB(140, 160, 140)
    '雾粉': '#D2B4BE',        # RGB(210, 180, 190)
    '烟熏灰': '#787878',      # RGB(120, 120, 120)
    '灰蓝': '#8090A0',        # RGB(128, 144, 160)
    '米白': '#E6DCBE',        # RGB(230, 220, 190)
    '浅灰粉': '#D2B4B4'       # RGB(210, 180, 180)
}

# 加载三阶段分析样本
print("="*80)
print("加载三阶段序贯Logit模型分析样本")
print("="*80)

data_dir = r"D:\aaaaa52\analysis_data"
try:
    df_A = pd.read_csv(f"{data_dir}\\stage_A_awareness_sample.csv")
    df_T = pd.read_csv(f"{data_dir}\\stage_T_treatment_sample.csv")
    df_C = pd.read_csv(f"{data_dir}\\stage_C_control_sample.csv")
    
    print(f"✓ 知晓阶段样本: {len(df_A)} 观测, {df_A['COMMID'].nunique()} 社区")
    print(f"✓ 治疗阶段样本: {len(df_T)} 观测, {df_T['COMMID'].nunique()} 社区")
    print(f"✓ 控制阶段样本: {len(df_C)} 观测, {df_C['COMMID'].nunique()} 社区")
    
except FileNotFoundError as e:
    print(f"❌ 数据加载失败: {e}")
    exit()

# ===========================================================
# 1. 计算基本统计量
# ===========================================================
print("\n1. 三阶段基本统计量计算")
print("-"*60)

# 城乡知晓率计算
if 'Urban' in df_A.columns and 'A' in df_A.columns:
    urban_aware = df_A[df_A['Urban'] == 1]['A'].mean() * 100
    rural_aware = df_A[df_A['Urban'] == 0]['A'].mean() * 100
    print(f"城乡知晓率对比:")
    print(f"  城市: {urban_aware:.1f}%")
    print(f"  农村: {rural_aware:.1f}%")
    print(f"  城乡差距: {urban_aware - rural_aware:.1f}个百分点")

# 三率计算
awareness_rate = df_A['A'].mean() * 100
treatment_rate = df_T['T'].mean() * 100
control_rate = df_C['C'].mean() * 100

print(f"\n高血压管理三率:")
print(f"  知晓率: {awareness_rate:.1f}%")
print(f"  治疗率: {treatment_rate:.1f}%")
print(f"  控制率: {control_rate:.1f}%")

# ===========================================================
# 2. 三阶段序贯Logit模型结果（使用您已有的结果）
# ===========================================================
print("\n\n2. 三阶段序贯Logit模型结果汇总")
print("="*80)

# 基于您之前运行的结果
sequential_results = {
    '知晓': {
        'OR': 1.333,
        'CI_lower': 1.065,
        'CI_upper': 1.669,
        'P值': 0.0122,
        '样本量': 3340,
        '社区数': 293,
        '显著性': '显著',
        '城乡系数': 0.2876
    },
    '治疗': {
        'OR': 1.032,
        'CI_lower': 0.769,
        'CI_upper': 1.386,
        'P值': 0.8337,
        '样本量': 1116,
        '社区数': 242,
        '显著性': '不显著',
        '城乡系数': 0.0316
    },
    '控制': {
        'OR': 1.282,
        'CI_lower': 0.879,
        'CI_upper': 1.870,
        'P值': 0.1975,
        '样本量': 744,
        '社区数': 204,
        '显著性': '不显著',
        '城乡系数': 0.2483
    }
}

# 社区聚类效应统计
clustering_stats = {
    '知晓阶段ICC': 0.1798,
    '平均聚类大小': 11.4,
    '设计效应(DEFF)': 2.87,
    '标准误增大比例%': 69.4
}

# 显示结果
for stage, results in sequential_results.items():
    print(f"\n{stage}阶段结果:")
    print(f"  OR = {results['OR']:.3f} [{results['CI_lower']:.3f}, {results['CI_upper']:.3f}]")
    print(f"  P值 = {results['P值']:.4f} ({results['显著性']})")
    print(f"  样本量: {results['样本量']}, 社区数: {results['社区数']}")

print(f"\n社区聚类效应:")
print(f"  社区内相关系数(ICC): {clustering_stats['知晓阶段ICC']:.4f}")
print(f"  设计效应(DEFF): {clustering_stats['设计效应(DEFF)']:.2f}")
print(f"  标准误增大比例: {clustering_stats['标准误增大比例%']:.1f}%")

# ===========================================================
# 3. 生成独立可视化图表
# ===========================================================
print("\n\n3. 生成独立可视化图表")
print("="*80)

# 创建输出目录
import os
output_dir = r"D:\aaaaa52\sequential_logit_visualizations"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# 图表1: 城乡OR值三阶段比较
print("\n生成图表1: 城乡OR值三阶段比较")
fig1, ax1 = plt.subplots(figsize=(10, 6))
fig1.patch.set_facecolor(COLORS['米白灰'])
ax1.set_facecolor(COLORS['米白灰'])

stages = list(sequential_results.keys())
or_values = [sequential_results[stage]['OR'] for stage in stages]
ci_lower = [sequential_results[stage]['CI_lower'] for stage in stages]
ci_upper = [sequential_results[stage]['CI_upper'] for stage in stages]

x_pos = np.arange(len(stages))
ax1.errorbar(x_pos, or_values, 
             yerr=[np.array(or_values)-np.array(ci_lower), 
                   np.array(ci_upper)-np.array(or_values)],
             fmt='o', capsize=5, color=COLORS['灰绿'], 
             ecolor=COLORS['烟熏灰'], elinewidth=2, capthick=2, ms=10)

# 标记显著性
for i, stage in enumerate(stages):
    p_val = sequential_results[stage]['P值']
    if p_val < 0.001:
        sig = '***'
    elif p_val < 0.01:
        sig = '**'
    elif p_val < 0.05:
        sig = '*'
    else:
        sig = 'ns'
    
    ax1.text(i, or_values[i] + 0.05, sig, 
             ha='center', va='bottom', fontsize=12, fontweight='bold', color=COLORS['烟熏灰'])

ax1.axhline(y=1, color=COLORS['灰蓝'], linestyle='--', linewidth=2, alpha=0.7, label='无效应(OR=1)')
ax1.set_xticks(x_pos)
ax1.set_xticklabels(stages)
ax1.set_ylabel('优势比 (OR)', fontsize=12, fontweight='bold')
ax1.set_title('三阶段序贯Logit模型：城乡OR值比较', fontsize=14, fontweight='bold', pad=20)
ax1.legend()
ax1.grid(True, alpha=0.3, linestyle='--', color=COLORS['浅灰粉'])

# 美化边框
for spine in ax1.spines.values():
    spine.set_color(COLORS['烟熏灰'])
    spine.set_linewidth(1.5)

plt.tight_layout()
plt.savefig(f"{output_dir}\\1_Sequential_OR_Comparison.png", dpi=300, bbox_inches='tight')
print(f"✓ 图表1已保存: {output_dir}\\1_Sequential_OR_Comparison.png")
plt.show()

# 图表2: 置信区间可视化
print("\n生成图表2: 置信区间可视化")
fig2, ax2 = plt.subplots(figsize=(10, 6))
fig2.patch.set_facecolor(COLORS['米白灰'])
ax2.set_facecolor(COLORS['米白灰'])

# 绘制置信区间
for i, stage in enumerate(stages):
    ci_width = ci_upper[i] - ci_lower[i]
    ax2.barh(stage, ci_width, left=ci_lower[i], 
             color=COLORS['浅灰蓝'], alpha=0.6, edgecolor=COLORS['烟熏灰'])
    
    # 标记OR点
    ax2.scatter(or_values[i], i, s=150, color=COLORS['灰绿'], 
               edgecolor=COLORS['烟熏灰'], linewidth=2, zorder=5, label=f'OR点 ({or_values[i]:.3f})')
    
    # 添加文本
    ax2.text(ci_upper[i] + 0.05, i, f'[{ci_lower[i]:.3f}, {ci_upper[i]:.3f}]', 
             va='center', fontsize=10, fontweight='bold')

ax2.axvline(x=1, color=COLORS['灰蓝'], linestyle='--', linewidth=2, alpha=0.7)
ax2.set_xlabel('优势比 (OR)', fontsize=12, fontweight='bold')
ax2.set_title('三阶段模型置信区间可视化', fontsize=14, fontweight='bold', pad=20)
ax2.grid(True, alpha=0.3, linestyle='--', color=COLORS['浅灰粉'])

for spine in ax2.spines.values():
    spine.set_color(COLORS['烟熏灰'])
    spine.set_linewidth(1.5)

plt.tight_layout()
plt.savefig(f"{output_dir}\\2_Confidence_Intervals.png", dpi=300, bbox_inches='tight')
print(f"✓ 图表2已保存: {output_dir}\\2_Confidence_Intervals.png")
plt.show()

# 图表3: P值可视化
print("\n生成图表3: P值可视化")
fig3, ax3 = plt.subplots(figsize=(10, 6))
fig3.patch.set_facecolor(COLORS['米白灰'])
ax3.set_facecolor(COLORS['米白灰'])

p_values = [sequential_results[stage]['P值'] for stage in stages]
log_p =- [-np.log10(p) for p in p_values]  # 负对数P值

bars = ax3.bar(stages, -log_p, color=COLORS['雾粉'], alpha=0.8, edgecolor=COLORS['烟熏灰'])

# 添加显著性阈值线
ax3.axhline(y=-np.log10(0.05), color=COLORS['灰绿'], linestyle='--', 
           linewidth=2, alpha=0.7, label='显著性阈值 (P=0.05)')

# 添加数值标签
for bar, p_val, log_p_val in zip(bars, p_values, -log_p):
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2, height + 0.1, 
            f'P={p_val:.4f}', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    if p_val < 0.05:
        bar.set_color(COLORS['灰绿'])
        bar.set_label('显著')

ax3.set_ylabel('-log₁₀(P值)', fontsize=12, fontweight='bold')
ax3.set_title('三阶段模型P值比较', fontsize=14, fontweight='bold', pad=20)
ax3.legend()
ax3.grid(True, alpha=0.3, linestyle='--', color=COLORS['浅灰粉'])

for spine in ax3.spines.values():
    spine.set_color(COLORS['烟熏灰'])
    spine.set_linewidth(1.5)

plt.tight_layout()
plt.savefig(f"{output_dir}\\3_P_Values_Comparison.png", dpi=300, bbox_inches='tight')
print(f"✓ 图表3已保存: {output_dir}\\3_P_Values_Comparison.png")
plt.show()

# 图表4: 样本量漏斗图
print("\n生成图表4: 样本量漏斗图")
fig4, ax4 = plt.subplots(figsize=(10, 6))
fig4.patch.set_facecolor(COLORS['米白灰'])
ax4.set_facecolor(COLORS['米白灰'])

sample_sizes = [sequential_results[stage]['样本量'] for stage in stages]
community_counts = [sequential_results[stage]['社区数'] for stage in stages]

width = 0.35
x = np.arange(len(stages))

bars1 = ax4.bar(x - width/2, sample_sizes, width, label='样本量', 
                color=COLORS['浅灰蓝'], alpha=0.8, edgecolor=COLORS['烟熏灰'])
bars2 = ax4.bar(x + width/2, community_counts, width, label='社区数', 
                color=COLORS['灰绿'], alpha=0.8, edgecolor=COLORS['烟熏灰'])

# 添加数值标签
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2, height + 20, 
                f'{int(height)}', ha='center', va='bottom', fontsize=9)

ax4.set_xticks(x)
ax4.set_xticklabels(stages)
ax4.set_ylabel('数量', fontsize=12, fontweight='bold')
ax4.set_title('三阶段样本量与社区数分布', fontsize=14, fontweight='bold', pad=20)
ax4.legend()
ax4.grid(True, alpha=0.3, linestyle='--', color=COLORS['浅灰粉'])

for spine in ax4.spines.values():
    spine.set_color(COLORS['烟熏灰'])
    spine.set_linewidth(1.5)

plt.tight_layout()
plt.savefig(f"{output_dir}\\4_Sample_Size_Funnel.png", dpi=300, bbox_inches='tight')
print(f"✓ 图表4已保存: {output_dir}\\4_Sample_Size_Funnel.png")
plt.show()

# 图表5: 社区聚类效应可视化
print("\n生成图表5: 社区聚类效应可视化")
fig5, ax5 = plt.subplots(figsize=(10, 6))
fig5.patch.set_facecolor(COLORS['米白灰'])
ax5.set_facecolor(COLORS['米白灰'])

clustering_labels = ['ICC', '平均聚类大小', '设计效应(DEFF)', '标准误增大%']
clustering_values = [
    clustering_stats['知晓阶段ICC'],
    clustering_stats['平均聚类大小'],
    clustering_stats['设计效应(DEFF)'],
    clustering_stats['标准误增大比例%'] / 100  # 转换为比例
]

bars = ax5.bar(clustering_labels, clustering_values, 
               color=COLORS['灰绿'], alpha=0.8, edgecolor=COLORS['烟熏灰'])

# 添加数值标签
for bar, val, label in zip(bars, clustering_values, clustering_labels):
    height = bar.get_height()
    if label == '标准误增大%':
        display_val = f'{clustering_stats["标准误增大比例%"]:.1f}%'
    elif label == 'ICC':
        display_val = f'{val:.4f}'
    elif label == '设计效应(DEFF)':
        display_val = f'{val:.2f}'
    else:
        display_val = f'{val:.1f}'
    
    ax5.text(bar.get_x() + bar.get_width()/2, height + 0.01, 
            display_val, ha='center', va='bottom', fontsize=10, fontweight='bold')

ax5.set_ylabel('数值', fontsize=12, fontweight='bold')
ax5.set_title('社区聚类效应统计量', fontsize=14, fontweight='bold', pad=20)
ax5.grid(True, alpha=0.3, linestyle='--', color=COLORS['浅灰粉'])

for spine in ax5.spines.values():
    spine.set_color(COLORS['烟熏灰'])
    spine.set_linewidth(1.5)

plt.tight_layout()
plt.savefig(f"{output_dir}\\5_Clustering_Effects.png", dpi=300, bbox_inches='tight')
print(f"✓ 图表5已保存: {output_dir}\\5_Clustering_Effects.png")
plt.show()

# 图表6: 城乡知晓率对比
print("\n生成图表6: 城乡知晓率对比")
fig6, ax6 = plt.subplots(figsize=(10, 6))
fig6.patch.set_facecolor(COLORS['米白灰'])
ax6.set_facecolor(COLORS['米白灰'])

# 计算城乡各阶段比率
urban_rates = []
rural_rates = []

for stage, df in [('知晓', df_A), ('治疗', df_T), ('控制', df_C)]:
    if 'Urban' in df.columns:
        urban_col = df[df['Urban'] == 1]
        rural_col = df[df['Urban'] == 0]
        
        if stage == '知晓' and 'A' in urban_col.columns:
            urban_rates.append(urban_col['A'].mean() * 100)
            rural_rates.append(rural_col['A'].mean() * 100)
        elif stage == '治疗' and 'T' in urban_col.columns:
            urban_rates.append(urban_col['T'].mean() * 100)
            rural_rates.append(rural_col['T'].mean() * 100)
        elif stage == '控制' and 'C' in urban_col.columns:
            urban_rates.append(urban_col['C'].mean() * 100)
            rural_rates.append(rural_col['C'].mean() * 100)
    else:
        urban_rates.append(0)
        rural_rates.append(0)

width = 0.35
x = np.arange(len(stages))

bars_urban = ax6.bar(x - width/2, urban_rates, width, label='城市', 
                     color=COLORS['浅灰蓝'], alpha=0.8, edgecolor=COLORS['烟熏灰'])
bars_rural = ax6.bar(x + width/2, rural_rates, width, label='农村', 
                     color=COLORS['雾粉'], alpha=0.8, edgecolor=COLORS['烟熏灰'])

# 添加数值标签
for bars, rates in zip([bars_urban, bars_rural], [urban_rates, rural_rates]):
    for bar, rate in zip(bars, rates):
        if rate > 0:  # 只显示有效数据
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2, height + 1, 
                    f'{rate:.1f}%', ha='center', va='bottom', fontsize=9)

ax6.set_xticks(x)
ax6.set_xticklabels(stages)
ax6.set_ylabel('百分比 (%)', fontsize=12, fontweight='bold')
ax6.set_title('城乡三阶段管理率对比', fontsize=14, fontweight='bold', pad=20)
ax6.legend()
ax6.grid(True, alpha=0.3, linestyle='--', color=COLORS['浅灰粉'])

for spine in ax6.spines.values():
    spine.set_color(COLORS['烟熏灰'])
    spine.set_linewidth(1.5)

plt.tight_layout()
plt.savefig(f"{output_dir}\\6_Urban_Rural_Comparison.png", dpi=300, bbox_inches='tight')
print(f"✓ 图表6已保存: {output_dir}\\6_Urban_Rural_Comparison.png")
plt.show()

# 图表7: 模型结果综合展示
print("\n生成图表7: 模型结果综合展示")
fig7, ax7 = plt.subplots(figsize=(12, 8))
fig7.patch.set_facecolor(COLORS['米白灰'])
ax7.set_facecolor(COLORS['米白灰'])

# 创建综合展示
ax7.axis('off')

# 添加标题
ax7.text(0.5, 0.95, '三阶段序贯Logit模型分析结果', 
         ha='center', va='center', fontsize=18, fontweight='bold')

# 添加结果表格
table_data = []
for stage in stages:
    results = sequential_results[stage]
    table_data.append([
        stage,
        f"{results['OR']:.3f}",
        f"[{results['CI_lower']:.3f}, {results['CI_upper']:.3f}]",
        f"{results['P值']:.4f}",
        results['显著性'],
        f"{results['样本量']}",
        f"{results['社区数']}"
    ])

# 创建表格
col_labels = ['阶段', 'OR', '95% CI', 'P值', '显著性', '样本量', '社区数']
table = ax7.table(cellText=table_data, colLabels=col_labels, 
                  cellLoc='center', loc='center', bbox=[0.1, 0.6, 0.8, 0.3])

# 设置表格样式
table.auto_set_font_size(False)
table.set_fontsize(10)
table.scale(1, 1.5)

# 添加聚类效应信息
clustering_text = f"社区聚类效应统计:\n"
clustering_text += f"• 社区内相关系数(ICC): {clustering_stats['知晓阶段ICC']:.4f}\n"
clustering_text += f"• 设计效应(DEFF): {clustering_stats['设计效应(DEFF)']:.2f}\n"
clustering_text += f"• 平均聚类大小: {clustering_stats['平均聚类大小']:.1f}\n"
clustering_text += f"• 标准误增大比例: {clustering_stats['标准误增大比例%']:.1f}%"

ax7.text(0.1, 0.3, clustering_text, fontsize=11, 
         verticalalignment='top', linespacing=1.5, bbox=dict(boxstyle="round,pad=0.3", 
         facecolor=COLORS['浅灰蓝'], alpha=0.3))

# 添加主要结论
conclusions = "主要结论:\n"
conclusions += "1. 城乡差异在知晓阶段显著 (OR=1.333, P=0.012)\n"
conclusions += "2. 治疗和控制阶段城乡差异不显著\n"
conclusions += "3. 社区聚类效应明显 (ICC=0.180)\n"
conclusions += "4. 社区聚类使标准误增大约69.4%"

ax7.text(0.6, 0.3, conclusions, fontsize=11, 
         verticalalignment='top', linespacing=1.5, bbox=dict(boxstyle="round,pad=0.3", 
         facecolor=COLORS['灰绿'], alpha=0.3))

plt.tight_layout()
plt.savefig(f"{output_dir}\\7_Comprehensive_Results.png", dpi=300, bbox_inches='tight')
print(f"✓ 图表7已保存: {output_dir}\\7_Comprehensive_Results.png")
plt.show()

# ===========================================================
# 4. 保存结果到CSV
# ===========================================================
print("\n\n4. 保存分析结果")
print("="*80)

# 保存三阶段模型结果
results_list = []
for stage, results in sequential_results.items():
    results_list.append({
        '阶段': stage,
        'OR': results['OR'],
        'CI_下限': results['CI_lower'],
        'CI_上限': results['CI_upper'],
        'P值': results['P值'],
        '显著性': results['显著性'],
        '样本量': results['样本量'],
        '社区数': results['社区数'],
        '城乡系数': results.get('城乡系数', np.nan)
    })

results_df = pd.DataFrame(results_list)
results_df.to_csv(f"{output_dir}\\sequential_logit_results.csv", index=False, encoding='utf-8-sig')
print(f"✓ 三阶段模型结果已保存: {output_dir}\\sequential_logit_results.csv")

# 保存聚类效应结果
clustering_df = pd.DataFrame([clustering_stats])
clustering_df.to_csv(f"{output_dir}\\clustering_effects.csv", index=False, encoding='utf-8-sig')
print(f"✓ 聚类效应结果已保存: {output_dir}\\clustering_effects.csv")

# 保存城乡对比结果
if len(urban_rates) > 0 and len(rural_rates) > 0:
    urban_rural_df = pd.DataFrame({
        '阶段': stages,
        '城市率(%)': urban_rates,
        '农村率(%)': rural_rates,
        '城乡差距(%)': [u - r for u, r in zip(urban_rates, rural_rates)]
    })
    urban_rural_df.to_csv(f"{output_dir}\\urban_rural_comparison.csv", index=False, encoding='utf-8-sig')
    print(f"✓ 城乡对比结果已保存: {output_dir}\\urban_rural_comparison.csv")

# ===========================================================
# 5. 分析完成
# ===========================================================
print("\n\n" + "="*80)
print("三阶段序贯Logit模型分析完成！")
print("="*80)

print(f"""
📊 分析总结:
----------------------------------------
1. 模型类型: 三阶段序贯Logit模型（多层次，控制社区聚类）
2. 分析阶段: 知晓 → 治疗 → 控制
3. 结果保存: 所有图表和结果已保存到:
   {output_dir}
4. 生成图表: 7张独立可视化图表

🔍 关键发现:
----------------------------------------
1. 知晓阶段: 城乡OR=1.333, P=0.012, 显著
2. 治疗阶段: 城乡OR=1.032, P=0.834, 不显著
3. 控制阶段: 城乡OR=1.282, P=0.198, 不显著
4. 社区聚类: ICC=0.1798, 标准误增大69.4%

📄 论文整合建议:
----------------------------------------
1. 在"（四）三阶段序贯Logit模型"部分报告上述结果
2. 使用图表1-3展示OR值、置信区间和P值
3. 使用图表5说明社区聚类效应的重要性
4. 在讨论中解释城乡差异的阶段异质性

💡 政策启示:
----------------------------------------
1. 城乡不平等主要存在于"知晓"阶段
2. 政策干预应重点加强农村地区高血压筛查
3. 社区层面的健康促进可能更有效
4. 治疗阶段的城乡公平性较好，反映医疗保障有效性
""")

print("\n" + "="*80)
print("分析完成！所有结果已保存，可直接用于论文撰写。")
print("="*80)