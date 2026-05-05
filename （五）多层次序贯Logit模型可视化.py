# -*- coding: utf-8 -*-
"""
Created on Mon May  4 01:22:49 2026

@author: admin
"""

import matplotlib.pyplot as plt
import numpy as np
import matplotlib.patches as mpatches

# ============================================================
# 1. 全局设置（确保Spyder不乱码）
# ============================================================
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

# ============================================================
# 2. 莫兰迪色系定义 (Morandi Color Palette)
# ============================================================
MORANDI = {
    'awareness': '#B08B8B',    # 灰粉色 (知晓阶段)
    'treatment': '#8FB99C',    # 灰绿色 (治疗阶段)
    'control': '#7E9AC1',      # 灰蓝色 (控制阶段)
    'background': '#EFEDE9',   # 米灰色背景
    'confidence': '#A89B9D',   # 置信区间颜色
    'text': '#4A4A4A'         # 深灰色文字
}

# ============================================================
# 3. 数据准备（直接使用您的GEE模型结果）
# ============================================================
stages = ['Awareness', 'Treatment', 'Control']
# 对应的莫兰迪颜色
colors = [MORANDI['awareness'], MORANDI['treatment'], MORANDI['control']]

or_values = [1.313, 0.996, 1.275]
ci_lower = [1.048, 0.740, 0.870]
ci_upper = [1.645, 1.340, 1.868]
p_values = [0.0178, 0.9781, 0.2124]
sample_sizes = [3340, 1105, 744]

# ============================================================
# 4. 创建画布和子图
# ============================================================
# 创建一个 1行2列 的画布，左侧大图，右侧小图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6), facecolor=MORANDI['background'])
fig.subplots_adjust(wspace=0.25)

# ------------------------------------------------------------
# 子图1: 主森林图 (Forest Plot)
# ------------------------------------------------------------
ax1.set_facecolor('white')
y_pos = np.arange(len(stages))

# 绘制置信区间线
for i in range(len(stages)):
    ax1.plot([ci_lower[i], ci_upper[i]], [i, i], 
             color=MORANDI['confidence'], linewidth=8, 
             solid_capstyle='round', alpha=0.8)
    
    # 绘制点估计（显著的点用莫兰迪色，不显著的用灰色）
    point_color = colors[i] if p_values[i] < 0.05 else '#CCCCCC'
    ax1.scatter(or_values[i], i, s=200, color=point_color, 
                edgecolor='white', linewidth=2, zorder=5)
    
    # 添加OR值和显著性星号
    sig_star = '*' if p_values[i] < 0.05 else ''
    ax1.text(or_values[i], i + 0.25, f'{or_values[i]:.3f}{sig_star}', 
             ha='center', va='bottom', fontsize=11, fontweight='bold',
             color=MORANDI['text'])

# 参考线
ax1.axvline(x=1, color='gray', linestyle='--', linewidth=1.5, alpha=0.8)

# 坐标轴设置
ax1.set_yticks(y_pos)
ax1.set_yticklabels(stages, fontsize=12, fontweight='bold', color=MORANDI['text'])
ax1.set_xlabel('Odds Ratio (OR) with 95% CI', fontsize=12, color=MORANDI['text'])
ax1.set_title('Urban–Rural Heterogeneity Across Hypertension Management Stages', 
              fontsize=14, fontweight='bold', pad=15, color=MORANDI['text'])
ax1.set_xlim(0.5, 2.2)
ax1.grid(True, axis='x', alpha=0.3, color=MORANDI['confidence'], linestyle=':')

# ------------------------------------------------------------
# 子图2: 样本量分布 (Sample Size Bar Chart)
# ------------------------------------------------------------
ax2.set_facecolor('white')

bars = ax2.bar(stages, sample_sizes, color=colors, 
                 edgecolor='white', linewidth=2, width=0.6)

# 添加样本量数值标签
for bar in bars:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 50,
             f'{int(height)}', ha='center', va='bottom', 
             fontsize=11, fontweight='bold', color=MORANDI['text'])

ax2.set_ylabel('Sample Size (N)', fontsize=12, color=MORANDI['text'])
ax2.set_title('Sample Size Distribution', 
              fontsize=14, fontweight='bold', pad=15, color=MORANDI['text'])
ax2.set_ylim(0, max(sample_sizes) * 1.2)
ax2.grid(True, axis='y', alpha=0.3, color=MORANDI['confidence'], linestyle=':')

# ------------------------------------------------------------
# 5. 保存和显示
# ------------------------------------------------------------
plt.tight_layout()
plt.savefig('GEE_Model_Results_Morandi.png', dpi=300, bbox_inches='tight', 
            facecolor=fig.get_facecolor())
plt.show()

print("\n✅ 莫兰迪色系可视化图片已生成: GEE_Model_Results_Morandi.png")