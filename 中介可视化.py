# -*- coding: utf-8 -*-
"""
Created on Sun May  3 17:04:26 2026

@author: admin
"""

"""
城乡差异传导机制 - 莫兰迪色系高级可视化图表
基于KHB中介效应分析结果
7张独立的高级图表
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.patches import FancyBboxPatch, ConnectionPatch
import seaborn as sns
import pandas as pd
import os
from matplotlib.colors import LinearSegmentedColormap

# ================================================================
# 1. 设置中文显示
# ================================================================
# 设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# 设置专业学术风格
mpl.rcParams.update({
    'font.size': 10,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 9,
    'figure.titlesize': 16,
    'figure.dpi': 300,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.1,
    'grid.alpha': 0.2,
    'grid.linestyle': '--',
})

# ================================================================
# 2. 定义莫兰迪色系
# ================================================================
# 莫兰迪色系 (Muted, low-saturation colors)
MORANDI_COLORS = {
    'dusty_blue': '#8A9B9B',      # 灰蓝色
    'sage_green': '#9CAF88',      # 鼠尾草绿
    'muted_pink': '#C9A8A8',      # 莫兰迪粉
    'warm_gray': '#B8B2A7',       # 暖灰色
    'clay_beige': '#D3C6B6',      # 粘土米色
    'slate_gray': '#7C7C7C',      # 板岩灰
    'moss_green': '#8B9662',      # 苔藓绿
    'terracotta': '#C17C74',      # 陶土色
    'lavender_gray': '#B4A7B6',   # 薰衣草灰
    'stone_blue': '#8FA3B5',      # 石蓝色
    'cream': '#F5F1E6',           # 奶油色背景
    'charcoal': '#4A4A4A',        # 木炭色文字
    'light_gray': '#E8E4D9',      # 浅灰色背景
}

# 定义特定用途的颜色
COLOR_SCHEME = {
    'primary': MORANDI_COLORS['dusty_blue'],      # 主色
    'secondary': MORANDI_COLORS['sage_green'],    # 辅色
    'accent': MORANDI_COLORS['terracotta'],       # 强调色
    'neutral': MORANDI_COLORS['warm_gray'],       # 中性色
    'background': MORANDI_COLORS['cream'],        # 背景色
    'text': MORANDI_COLORS['charcoal'],           # 文字色
    'urban': MORANDI_COLORS['stone_blue'],        # 城市
    'rural': MORANDI_COLORS['moss_green'],        # 农村
    'significant': MORANDI_COLORS['sage_green'],  # 显著
    'non_significant': MORANDI_COLORS['warm_gray'],  # 不显著
    'direct_effect': MORANDI_COLORS['dusty_blue'],    # 直接效应
    'indirect_effect': MORANDI_COLORS['muted_pink'],  # 间接效应
}

# ================================================================
# 3. 准备数据
# ================================================================
# 中介效应分析结果
mediation_data = {
    '中介变量': ['教育年限', '对数收入', '最高学历'],
    '总效应': [0.3294, 0.3294, 0.3294],
    '直接效应': [0.2547, 0.3294, 0.2430],
    '间接效应': [0.0747, 0.0000, 0.0865],
    'CI_下限': [0.0469, -0.0336, 0.0591],
    'CI_上限': [0.1072, 0.0288, 0.1197],
    'P值': [0.0000, 0.9985, 0.0000],
    '中介比例': [22.7, 0.0, 26.2],
    '显著性': ['显著', '不显著', '显著']
}

mediation_df = pd.DataFrame(mediation_data)

# 描述性统计
descriptive_stats = {
    '变量': ['知晓率', '教育年限', '对数收入', '最高学历', '年龄', '男性', '合并症'],
    '城市': [0.374, 23.440, 6.366, 2.554, 46.520, 0.724, 0.045],
    '农村': [0.296, 21.821, 6.342, 2.187, 46.386, 0.782, 0.029],
    '差值': [0.078, 1.618, 0.024, 0.367, 0.134, -0.058, 0.016],
    'P值': [0.0000, 0.0000, 0.5487, 0.0000, 0.7163, 0.0001, 0.0147]
}

descriptive_df = pd.DataFrame(descriptive_stats)

# 创建输出目录
output_dir = r"D:\aaaaa52\morandi_visualizations"
if not os.path.exists(output_dir):
    os.makedirs(output_dir)

# ================================================================
# 图表1: 森林图 (Forest Plot) - 莫兰迪风格
# ================================================================
print("生成图表1: 莫兰迪森林图")
fig1, ax1 = plt.subplots(figsize=(10, 6))
fig1.patch.set_facecolor(COLOR_SCHEME['background'])
ax1.set_facecolor('white')

mediators = mediation_df['中介变量']
indirect_effects = mediation_df['间接效应']
ci_lower = mediation_df['CI_下限']
ci_upper = mediation_df['CI_上限']
p_values = mediation_df['P值']
mediation_props = mediation_df['中介比例']

y_pos = np.arange(len(mediators))
colors = [COLOR_SCHEME['significant'] if p < 0.05 else COLOR_SCHEME['non_significant'] for p in p_values]

# 绘制背景条
for i in range(len(mediators)):
    if i % 2 == 0:
        rect = plt.Rectangle((-0.05, i-0.4), 0.3, 0.8, 
                            color=MORANDI_COLORS['light_gray'], alpha=0.3, zorder=0)
        ax1.add_patch(rect)

# 绘制置信区间
for i, (lower, upper, color) in enumerate(zip(ci_lower, ci_upper, colors)):
    # 置信区间线
    ax1.hlines(y=i, xmin=lower, xmax=upper, color=color, linewidth=2.5, alpha=0.8)
    # 置信区间端帽
    ax1.plot([lower, upper], [i, i], '|', color=color, markersize=8, markeredgewidth=2)
    
# 绘制间接效应点
scatter = ax1.scatter(indirect_effects, y_pos, s=120, c=colors, 
                     edgecolors='white', linewidths=1.5, zorder=5, marker='o')

# 添加无效线
ax1.axvline(x=0, color=COLOR_SCHEME['neutral'], linestyle='--', 
           linewidth=1, alpha=0.6, zorder=1)

# 添加数值标签
for i, (effect, lower, upper, p_val, prop, mediator) in enumerate(zip(indirect_effects, ci_lower, ci_upper, p_values, mediation_props, mediators)):
    # 效应值
    ax1.text(0.11, i, f'{effect:.4f}', va='center', fontsize=9, fontweight='medium', 
            color=COLOR_SCHEME['text'])
    # 置信区间
    ax1.text(0.13, i, f'[{lower:.4f}, {upper:.4f}]', va='center', fontsize=8, 
            color=COLOR_SCHEME['neutral'])
    # P值
    p_str = f'P = {p_val:.4f}'
    if p_val < 0.001:
        p_str = 'P < 0.001'
    ax1.text(0.16, i, p_str, va='center', fontsize=8, 
            color=COLOR_SCHEME['text'], fontstyle='italic')
    # 中介比例
    ax1.text(0.20, i, f'{prop:.1f}%', va='center', fontsize=9, fontweight='medium',
            color=COLOR_SCHEME['accent'])

# 设置坐标轴
ax1.set_yticks(y_pos)
ax1.set_yticklabels(mediators, fontweight='medium')
ax1.set_xlabel('间接效应值 (Logit尺度)', fontsize=11, fontweight='medium', color=COLOR_SCHEME['text'])
ax1.set_xlim(-0.05, 0.25)
ax1.set_ylim(-0.5, 2.5)

# 添加列标题
ax1.text(0.11, 2.8, '效应值', fontsize=9, fontweight='medium', ha='center', color=COLOR_SCHEME['text'])
ax1.text(0.13, 2.8, '95% CI', fontsize=9, fontweight='medium', ha='center', color=COLOR_SCHEME['text'])
ax1.text(0.16, 2.8, 'P值', fontsize=9, fontweight='medium', ha='center', color=COLOR_SCHEME['text'])
ax1.text(0.20, 2.8, '中介比例', fontsize=9, fontweight='medium', ha='center', color=COLOR_SCHEME['text'])

# 美化边框
for spine in ax1.spines.values():
    spine.set_color(COLOR_SCHEME['neutral'])
    spine.set_linewidth(0.5)

# 添加标题
ax1.set_title('城乡差异传导机制：中介效应分解', fontsize=13, fontweight='medium', 
              pad=20, color=COLOR_SCHEME['text'])

plt.tight_layout()
plt.savefig(f"{output_dir}\\1_莫兰迪森林图.png", dpi=300, bbox_inches='tight', 
            facecolor=fig1.get_facecolor())
print(f"✓ 图表1已保存: {output_dir}\\1_莫兰迪森林图.png")
plt.show()

# ================================================================
# 图表2: 简约路径图
# ================================================================
print("\n生成图表2: 简约路径图")
fig2, ax2 = plt.subplots(figsize=(10, 8))
fig2.patch.set_facecolor(COLOR_SCHEME['background'])
ax2.set_facecolor('white')
ax2.axis('off')

# 定义节点位置
nodes = {
    '城乡': (0.1, 0.5),
    '知晓': (0.9, 0.5),
    '教育': (0.4, 0.7),
    '收入': (0.4, 0.5),
    '学历': (0.4, 0.3)
}

# 绘制节点
node_colors = [COLOR_SCHEME['urban'], COLOR_SCHEME['accent'], 
               COLOR_SCHEME['direct_effect'], COLOR_SCHEME['neutral'], 
               COLOR_SCHEME['secondary']]

node_sizes = [0.05, 0.05, 0.04, 0.03, 0.04]  # 不同大小的节点

for i, (node_name, (x, y)) in enumerate(nodes.items()):
    # 绘制节点
    circle = plt.Circle((x, y), node_sizes[i], color=node_colors[i], alpha=0.8, 
                       edgecolor='white', linewidth=1, zorder=5)
    ax2.add_patch(circle)
    
    # 添加节点标签
    ax2.text(x, y, node_name, ha='center', va='center', fontsize=9, 
            fontweight='medium', color='white', zorder=6)

# 绘制路径
paths = [
    ('城乡', '教育', MORANDI_COLORS['dusty_blue'], 0.7, 2),
    ('教育', '知晓', MORANDI_COLORS['dusty_blue'], 0.7, 2),
    ('城乡', '收入', MORANDI_COLORS['warm_gray'], 0.3, 1),
    ('收入', '知晓', MORANDI_COLORS['warm_gray'], 0.3, 1),
    ('城乡', '学历', MORANDI_COLORS['sage_green'], 0.7, 2),
    ('学历', '知晓', MORANDI_COLORS['sage_green'], 0.7, 2),
    ('城乡', '知晓', MORANDI_COLORS['terracotta'], 0.9, 3)
]

for start, end, color, alpha, width in paths:
    if start in nodes and end in nodes:
        x1, y1 = nodes[start]
        x2, y2 = nodes[end]
        
        # 简单的直线路径
        ax2.plot([x1, x2], [y1, y2], color=color, linewidth=width, 
                alpha=alpha, zorder=1, solid_capstyle='round')
        
        # 添加路径标签
        if start == '城乡' and end == '知晓':
            label = '直接: 0.2547'
            mid_x, mid_y = (x1+x2)/2, (y1+y2)/2
            ax2.text(mid_x, mid_y-0.05, label, ha='center', va='top', 
                    fontsize=8, fontweight='medium', color=color,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.9))

# 设置图表范围
ax2.set_xlim(0, 1)
ax2.set_ylim(0, 1)

# 添加标题
ax2.set_title('城乡效应传导路径图', fontsize=13, fontweight='medium', 
              pad=20, color=COLOR_SCHEME['text'])

plt.tight_layout()
plt.savefig(f"{output_dir}\\2_简约路径图.png", dpi=300, bbox_inches='tight',
            facecolor=fig2.get_facecolor())
print(f"✓ 图表2已保存: {output_dir}\\2_简约路径图.png")
plt.show()

# ================================================================
# 图表3: 堆叠面积图
# ================================================================
print("\n生成图表3: 堆叠面积图")
fig3, ax3 = plt.subplots(figsize=(10, 6))
fig3.patch.set_facecolor(COLOR_SCHEME['background'])
ax3.set_facecolor('white')

# 数据准备
total_effect = mediation_df['总效应'].iloc[0]
direct_effect = mediation_df['直接效应'].mean()
indirect_effects = mediation_df['间接效应'].values
mediators = mediation_df['中介变量']
colors = [MORANDI_COLORS['dusty_blue'], MORANDI_COLORS['warm_gray'], MORANDI_COLORS['sage_green']]

# 创建堆叠数据
x = [0]  # 单一条形
cumulative = 0
bottom_values = []

# 绘制堆叠条形
for i, (mediator, effect, color) in enumerate(zip(mediators, indirect_effects, colors)):
    if effect > 0:
        bar = ax3.bar(x, effect, bottom=cumulative, width=0.6, 
                     color=color, edgecolor='white', linewidth=0.5,
                     alpha=0.8, label=f'{mediator}')
        cumulative += effect
        bottom_values.append(cumulative - effect)
        
        # 在条形内部添加标签
        if effect > 0.01:
            ax3.text(0, cumulative - effect/2, f'{effect:.4f}\n({mediation_df["中介比例"].iloc[i]:.1f}%)', 
                    ha='center', va='center', fontsize=8, fontweight='medium', color='white')

# 添加直接效应条
direct_bar = ax3.bar(x, direct_effect, bottom=cumulative, width=0.6,
                    color=MORANDI_COLORS['terracotta'], edgecolor='white', 
                    linewidth=0.5, alpha=0.8, label='直接效应')
ax3.text(0, cumulative + direct_effect/2, f'{direct_effect:.4f}', 
        ha='center', va='center', fontsize=9, fontweight='medium', color='white')

# 添加总效应线
ax3.axhline(y=total_effect, color=MORANDI_COLORS['slate_gray'], linestyle='--', 
           linewidth=1.5, alpha=0.6, label='总效应')
ax3.text(0.7, total_effect, f'总效应: {total_effect:.4f}', 
        ha='left', va='center', fontsize=9, fontweight='medium', 
        color=MORANDI_COLORS['slate_gray'])

# 设置坐标轴
ax3.set_xticks([0])
ax3.set_xticklabels(['城乡效应分解'], fontweight='medium')
ax3.set_ylabel('效应值 (Logit尺度)', fontsize=11, fontweight='medium', color=COLOR_SCHEME['text'])
ax3.set_ylim(0, total_effect * 1.2)

# 美化边框
for spine in ax3.spines.values():
    spine.set_color(COLOR_SCHEME['neutral'])
    spine.set_linewidth(0.5)

# 添加图例
ax3.legend(loc='upper right', frameon=True, framealpha=0.9, 
          edgecolor=COLOR_SCHEME['neutral'])

# 添加标题
ax3.set_title('城乡效应构成分解', fontsize=13, fontweight='medium', 
              pad=20, color=COLOR_SCHEME['text'])

# 添加比例说明
prop_text = f"总中介: {mediation_df['中介比例'].sum():.1f}%\n"
prop_text += f"直接效应: {(direct_effect/total_effect*100):.1f}%"
ax3.text(0.02, 0.95, prop_text, transform=ax3.transAxes, fontsize=9,
        verticalalignment='top', bbox=dict(boxstyle="round,pad=0.3", 
        facecolor='white', alpha=0.9, edgecolor=COLOR_SCHEME['neutral']))

plt.tight_layout()
plt.savefig(f"{output_dir}\\3_堆叠面积图.png", dpi=300, bbox_inches='tight',
            facecolor=fig3.get_facecolor())
print(f"✓ 图表3已保存: {output_dir}\\3_堆叠面积图.png")
plt.show()

# ================================================================
# 图表4: 城乡对比条形图
# ================================================================
print("\n生成图表4: 城乡对比条形图")
fig4, ax4 = plt.subplots(figsize=(12, 6))
fig4.patch.set_facecolor(COLOR_SCHEME['background'])
ax4.set_facecolor('white')

# 数据
variables = descriptive_df['变量'][:4]  # 只取前4个变量
urban_values = descriptive_df['城市'][:4]
rural_values = descriptive_df['农村'][:4]
p_values = descriptive_df['P值'][:4]

x = np.arange(len(variables))
width = 0.35

# 绘制条形
bars1 = ax4.bar(x - width/2, urban_values, width, 
                color=COLOR_SCHEME['urban'], alpha=0.8, 
                edgecolor='white', linewidth=0.5, label='城市')
bars2 = ax4.bar(x + width/2, rural_values, width, 
                color=COLOR_SCHEME['rural'], alpha=0.8, 
                edgecolor='white', linewidth=0.5, label='农村')

# 添加数值标签
for bars, values in zip([bars1, bars2], [urban_values, rural_values]):
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax4.text(bar.get_x() + bar.get_width()/2, height + 0.01, 
                f'{val:.3f}', ha='center', va='bottom', fontsize=8, 
                fontweight='medium')

# 添加显著性标记
for i, p_val in enumerate(p_values):
    if p_val < 0.05:
        y_pos = max(urban_values[i], rural_values[i]) + 0.05
        sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*'
        ax4.text(i, y_pos, sig, ha='center', va='bottom', 
                fontsize=10, fontweight='bold', color=COLOR_SCHEME['accent'])

# 设置坐标轴
ax4.set_xticks(x)
ax4.set_xticklabels(variables, fontweight='medium')
ax4.set_ylabel('数值', fontsize=11, fontweight='medium', color=COLOR_SCHEME['text'])

# 添加网格
ax4.grid(True, axis='y', alpha=0.1, linestyle='-', color=COLOR_SCHEME['neutral'])

# 美化边框
for spine in ax4.spines.values():
    spine.set_color(COLOR_SCHEME['neutral'])
    spine.set_linewidth(0.5)

# 添加图例
ax4.legend(loc='upper right', frameon=True, framealpha=0.9, 
          edgecolor=COLOR_SCHEME['neutral'])

# 添加标题
ax4.set_title('城乡关键变量对比', fontsize=13, fontweight='medium', 
              pad=20, color=COLOR_SCHEME['text'])

plt.tight_layout()
plt.savefig(f"{output_dir}\\4_城乡对比图.png", dpi=300, bbox_inches='tight',
            facecolor=fig4.get_facecolor())
print(f"✓ 图表4已保存: {output_dir}\\4_城乡对比图.png")
plt.show()

# ================================================================
# 图表5: 圆环图
# ================================================================
print("\n生成图表5: 莫兰迪圆环图")
fig5, ax5 = plt.subplots(figsize=(8, 8), subplot_kw=dict(aspect="equal"))
fig5.patch.set_facecolor(COLOR_SCHEME['background'])
ax5.set_facecolor(COLOR_SCHEME['background'])

# 数据
mediators = mediation_df['中介变量']
props = mediation_df['中介比例']
colors = [MORANDI_COLORS['dusty_blue'], MORANDI_COLORS['warm_gray'], MORANDI_COLORS['sage_green']]

# 过滤掉比例为0的部分
nonzero_mask = props > 0
nonzero_mediators = mediators[nonzero_mask]
nonzero_props = props[nonzero_mask]
nonzero_colors = [colors[i] for i, mask in enumerate(nonzero_mask) if mask]

# 计算直接效应比例
direct_prop = 100 - nonzero_props.sum()
if direct_prop > 0:
    all_mediators = list(nonzero_mediators) + ['直接效应']
    all_props = list(nonzero_props) + [direct_prop]
    all_colors = nonzero_colors + [MORANDI_COLORS['terracotta']]
else:
    all_mediators = nonzero_mediators
    all_props = nonzero_props
    all_colors = nonzero_colors

# 创建圆环图
wedges, texts, autotexts = ax5.pie(all_props, colors=all_colors, 
                                   startangle=90, counterclock=False,
                                   wedgeprops=dict(width=0.4, edgecolor='white', linewidth=0.5),
                                   autopct='%1.1f%%', pctdistance=0.85)

# 美化百分比文本
for autotext in autotexts:
    autotext.set_color('white')
    autotext.set_fontweight('medium')
    autotext.set_fontsize(8)

# 创建图例
legend_elements = []
for mediator, prop, color in zip(all_mediators, all_props, all_colors):
    if mediator in mediation_df['中介变量'].values:
        idx = list(mediation_df['中介变量']).index(mediator)
        effect = mediation_df['间接效应'].iloc[idx]
        sig = mediation_df['显著性'].iloc[idx]
        legend_label = f'{mediator}: {effect:.4f} ({sig})'
    else:
        legend_label = f'{mediator}: {direct_effect:.4f}'
    
    legend_elements.append(plt.Rectangle((0,0),1,1, facecolor=color, label=legend_label))

ax5.legend(handles=legend_elements, loc='center left', bbox_to_anchor=(1, 0.5),
          frameon=True, framealpha=0.9, edgecolor=COLOR_SCHEME['neutral'])

# 添加标题
ax5.set_title('城乡效应构成比例', fontsize=13, fontweight='medium', 
              pad=20, color=COLOR_SCHEME['text'])

# 在中心添加总效应
center_text = f"总效应\n{total_effect:.4f}"
ax5.text(0, 0, center_text, ha='center', va='center', fontsize=11, 
        fontweight='medium', color=COLOR_SCHEME['text'])

plt.tight_layout()
plt.savefig(f"{output_dir}\\5_圆环图.png", dpi=300, bbox_inches='tight',
            facecolor=fig5.get_facecolor())
print(f"✓ 图表5已保存: {output_dir}\\5_圆环图.png")
plt.show()

# ================================================================
# 图表6: 散点矩阵图
# ================================================================
print("\n生成图表6: 散点矩阵图")
fig6, ax6 = plt.subplots(figsize=(10, 8))
fig6.patch.set_facecolor(COLOR_SCHEME['background'])
ax6.set_facecolor('white')

# 创建散点图
x = mediation_df['中介比例']
y = mediation_df['间接效应']
sizes = mediation_df['间接效应'] * 500  # 根据效应大小调整点的大小
colors_scatter = []
for p in mediation_df['P值']:
    if p < 0.05:
        colors_scatter.append(COLOR_SCHEME['significant'])
    else:
        colors_scatter.append(COLOR_SCHEME['non_significant'])

# 绘制散点
scatter = ax6.scatter(x, y, s=sizes, c=colors_scatter, alpha=0.7, 
                     edgecolors='white', linewidths=1, zorder=5)

# 添加回归线
z = np.polyfit(x, y, 1)
p = np.poly1d(z)
x_line = np.linspace(min(x), max(x), 100)
ax6.plot(x_line, p(x_line), color=COLOR_SCHEME['neutral'], 
        linewidth=1, alpha=0.5, linestyle='--', zorder=1)

# 添加标签
for i, (mediator, xi, yi) in enumerate(zip(mediation_df['中介变量'], x, y)):
    ax6.text(xi, yi, mediator, fontsize=9, ha='center', va='bottom',
            bbox=dict(boxstyle="round,pad=0.2", facecolor='white', 
                     alpha=0.8, edgecolor='none'))

# 设置坐标轴
ax6.set_xlabel('中介比例 (%)', fontsize=11, fontweight='medium', color=COLOR_SCHEME['text'])
ax6.set_ylabel('间接效应值', fontsize=11, fontweight='medium', color=COLOR_SCHEME['text'])

# 添加网格
ax6.grid(True, alpha=0.1, linestyle='-', color=COLOR_SCHEME['neutral'])

# 美化边框
for spine in ax6.spines.values():
    spine.set_color(COLOR_SCHEME['neutral'])
    spine.set_linewidth(0.5)

# 添加标题
ax6.set_title('中介效应与中介比例关系', fontsize=13, fontweight='medium', 
              pad=20, color=COLOR_SCHEME['text'])

plt.tight_layout()
plt.savefig(f"{output_dir}\\6_散点矩阵图.png", dpi=300, bbox_inches='tight',
            facecolor=fig6.get_facecolor())
print(f"✓ 图表6已保存: {output_dir}\\6_散点矩阵图.png")
plt.show()

# ================================================================
# 图表7: 极坐标雷达图
# ================================================================
print("\n生成图表7: 极坐标雷达图")
fig7 = plt.figure(figsize=(8, 8))
ax7 = fig7.add_subplot(111, projection='polar')
fig7.patch.set_facecolor(COLOR_SCHEME['background'])
ax7.set_facecolor(COLOR_SCHEME['background'])

# 数据准备
categories = ['总效应', '直接效应', '教育中介', '收入中介', '学历中介']
values = [total_effect, direct_effect, 
          mediation_df['间接效应'].iloc[0], 
          mediation_df['间接效应'].iloc[1], 
          mediation_df['间接效应'].iloc[2]]

# 标准化到0-1范围
max_val = max(values)
norm_values = [v/max_val for v in values]

# 角度计算
N = len(categories)
angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
angles += angles[:1]  # 闭合图形
norm_values += norm_values[:1]  # 闭合图形

# 绘制雷达图
ax7.plot(angles, norm_values, color=COLOR_SCHEME['primary'], linewidth=2, marker='o')
ax7.fill(angles, norm_values, color=COLOR_SCHEME['primary'], alpha=0.2)

# 设置刻度标签
ax7.set_xticks(angles[:-1])
ax7.set_xticklabels(categories, fontsize=9, color=COLOR_SCHEME['text'])

# 设置径向网格
ax7.set_ylim(0, 1.2)
ax7.set_yticks([0.2, 0.4, 0.6, 0.8, 1.0])
ax7.set_yticklabels(['0.2', '0.4', '0.6', '0.8', '1.0'], fontsize=7, 
                   color=COLOR_SCHEME['neutral'])
ax7.grid(True, alpha=0.2, color=COLOR_SCHEME['neutral'])

# 添加标题
ax7.set_title('效应构成雷达图', fontsize=13, fontweight='medium', 
              pad=20, color=COLOR_SCHEME['text'])

plt.tight_layout()
plt.savefig(f"{output_dir}\\7_雷达图.png", dpi=300, bbox_inches='tight',
            facecolor=fig7.get_facecolor())
print(f"✓ 图表7已保存: {output_dir}\\7_雷达图.png")
plt.show()

# ================================================================
# 图表8: 热力图风格比较
# ================================================================
print("\n生成图表8: 热力图风格比较")
fig8, ax8 = plt.subplots(figsize=(10, 6))
fig8.patch.set_facecolor(COLOR_SCHEME['background'])
ax8.set_facecolor('white')

# 创建热力图数据
heatmap_data = np.array([
    mediation_df['总效应'],
    mediation_df['直接效应'],
    mediation_df['间接效应'],
    mediation_df['中介比例']/100
]).T

# 创建莫兰迪色系热力图
from matplotlib.colors import LinearSegmentedColormap
morandi_cmap = LinearSegmentedColormap.from_list('morandi', 
    [MORANDI_COLORS['clay_beige'], MORANDI_COLORS['terracotta']], N=256)

# 绘制热力图
im = ax8.imshow(heatmap_data, cmap=morandi_cmap, aspect='auto', vmin=0, vmax=0.35)

# 添加数值标签
for i in range(len(mediators)):
    for j in range(4):
        value = heatmap_data[i, j]
        if j < 3:  # 效应值
            display_val = f'{value:.4f}'
        else:  # 比例
            display_val = f'{value*100:.1f}%'
        
        color = 'white' if value > 0.2 else COLOR_SCHEME['text']
        ax8.text(j, i, display_val, ha='center', va='center', 
                color=color, fontsize=8, fontweight='medium')

# 设置坐标轴
ax8.set_xticks(range(4))
ax8.set_xticklabels(['总效应', '直接效应', '间接效应', '中介比例'], fontweight='medium')
ax8.set_yticks(range(len(mediators)))
ax8.set_yticklabels(mediators, fontweight='medium')

# 添加颜色条
cbar = fig8.colorbar(im, ax=ax8, fraction=0.046, pad=0.04)
cbar.set_label('数值', fontsize=9, labelpad=10)
cbar.ax.tick_params(labelsize=7)

# 美化边框
for spine in ax8.spines.values():
    spine.set_color(COLOR_SCHEME['neutral'])
    spine.set_linewidth(0.5)

# 添加标题
ax8.set_title('中介效应多维度比较', fontsize=13, fontweight='medium', 
              pad=20, color=COLOR_SCHEME['text'])

plt.tight_layout()
plt.savefig(f"{output_dir}\\8_热力图比较.png", dpi=300, bbox_inches='tight',
            facecolor=fig8.get_facecolor())
print(f"✓ 图表8已保存: {output_dir}\\8_热力图比较.png")
plt.show()

# ================================================================
# 完成消息
# ================================================================
print(f"\n{'='*60}")
print("莫兰迪色系高级可视化图表生成完成!")
print(f"{'='*60}")
print(f"\n📊 已生成8张高级图表，保存至: {output_dir}")
print("\n图表列表:")
print("1. 莫兰迪森林图 - 中介效应分解")
print("2. 简约路径图 - 效应传导路径")
print("3. 堆叠面积图 - 效应构成分解")
print("4. 城乡对比图 - 关键变量比较")
print("5. 圆环图 - 效应构成比例")
print("6. 散点矩阵图 - 效应与比例关系")
print("7. 雷达图 - 多维度效应展示")
print("8. 热力图 - 多维度比较")

print(f"\n🎨 设计特点:")
print("• 莫兰迪色系 (柔和、低饱和度、高级感)")
print("• 专业学术风格")
print("• 高清分辨率 (300 DPI)")
print("• 完整的中文显示支持")
print("• 适合高端学术发表")

print(f"\n💡 使用建议:")
print("• 图表1-3适合论文主体部分")
print("• 图表4-6适合结果展示")
print("• 图表7-8适合方法学附录")
print("• 所有图表可直接用于高端学术报告")

print(f"\n✅ 莫兰迪色系可视化代码执行完毕!")