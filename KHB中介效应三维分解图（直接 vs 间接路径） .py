# -*- coding: utf-8 -*-
"""
Created on Tue May  5 01:42:30 2026

@author: admin
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 数据：总效应、直接效应、各中介间接效应 (基于知晓阶段 Logit Coef 0.2725)
effects = {
    'Total': 0.2725,
    'Direct': 0.1113,  # 0.2725 - 0.0865 - 0.0747
    'Edu_Years': 0.0747,
    'Edu_Level': 0.0865,
    'Income': 0.0000
}
categories = list(effects.keys())
values = list(effects.values())

# 3D散atter/Bar 位置
x = np.arange(len(categories))
y = np.zeros(len(categories))
z = values

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')
# 绘制3D柱状图
dx = 0.4 * np.ones_like(z)
dy = 0.4 * np.ones_like(z)
dz = z
ax.bar3d(x, y, np.zeros_like(z), dx, dy, dz, 
         color=['#2C3E50', '#E74C3C', '#3498DB', '#9B59B6', '#95A5A6'], 
         alpha=0.85, edgecolor='white')

# 标注数值
for i in range(len(categories)):
    ax.text(x[i], y[i], z[i] + 0.01, f'{z[i]:.4f}', ha='center', va='bottom', fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels(categories)
ax.set_yticks([0])
ax.set_yticklabels(['KHB Mediation'])
ax.set_zlabel('Logit Coefficient Value', labelpad=10)
ax.set_title('3D Visualization of KHB Mediation Effect Decomposition (Awareness Stage)', pad=20)
ax.view_init(elev=20, azim=-70)

plt.savefig('Fig2_3D_KHB_Mediation.png', dpi=300, bbox_inches='tight')
plt.show()