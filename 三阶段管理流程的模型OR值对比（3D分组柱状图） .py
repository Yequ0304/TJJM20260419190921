# -*- coding: utf-8 -*-
"""
Created on Tue May  5 01:41:35 2026

@author: admin
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# 数据整理：阶段(3) x 模型(2)
stages = ['Awareness', 'Treatment', 'Control']
models = ['Single-stage', 'Multilevel']

# OR值数据 (对应你论文Table 1和参数估计结果)
or_values = np.array([
    [1.333, 1.313],  # Awareness
    [1.032, 0.996],  # Treatment
    [1.282, 1.275]   # Control
])

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# 柱状图位置
xpos = np.arange(len(stages))
ypos = np.arange(len(models))
xpos, ypos = np.meshgrid(xpos, ypos, indexing="ij")
xpos = xpos.flatten()
ypos = ypos.flatten()
zpos = np.zeros_like(xpos)

# 柱体尺寸
dx = 0.3 * np.ones_like(zpos)
dy = 0.3 * np.ones_like(zpos)
dz = or_values.flatten()

# 颜色映射
colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
bar_colors = [colors[i] for i in xpos]

ax.bar3d(xpos, ypos, zpos, dx, dy, dz, color=bar_colors, alpha=0.8, edgecolor='black')

# 参考面 OR=1 (无差异线)
x_plane = np.array([-0.5, 2.5])
y_plane = np.array([-0.5, 1.5])
X_plane, Y_plane = np.meshgrid(x_plane, y_plane)
Z_plane = np.ones_like(X_plane)
ax.plot_surface(X_plane, Y_plane, Z_plane, alpha=0.2, color='gray', linestyle='--')

# 坐标轴设置
ax.set_xticks([0, 1, 2])
ax.set_xticklabels(stages)
ax.set_yticks([0, 1])
ax.set_yticklabels(models)
ax.set_zlabel('Odds Ratio (OR)', labelpad=10)
ax.set_title('3D Comparison of Urban-Rural OR across Hypertension Management Stages', pad=20)
ax.view_init(elev=25, azim=-60)

plt.savefig('Fig1_3D_OR_Comparison.png', dpi=300, bbox_inches='tight')
plt.show()