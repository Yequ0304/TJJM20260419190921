# -*- coding: utf-8 -*-
"""
Created on Tue May  5 01:45:36 2026

@author: admin
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


coeff_data = np.array([
    [0.28, 0.26, 0.27],  # Female (Age 18-44, 45-59, 60+)
    [0.27, 0.29, 0.26]   # Male
])

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# 网格
x = np.arange(3)  # Age groups
y = np.arange(2)  # Gender
x, y = np.meshgrid(x, y)
z = coeff_data

# 绘制线框体现趋势
ax.plot_wireframe(x, y, z, color='#E67E22', linewidth=2.5, alpha=0.9)
# 绘制散点
ax.scatter(x, y, z, color='#C0392B', s=120, depthshade=True)

# 标注
for i in range(2):
    for j in range(3):
        ax.text(j, i, z[i, j], f'{z[i, j]:.2f}', ha='center', fontsize=8)

ax.set_xticks([0, 1, 2])
ax.set_xticklabels(['18-44', '45-59', '60+'])
ax.set_yticks([0, 1])
ax.set_yticklabels(['Female', 'Male'])
ax.set_zlabel('Urban Coefficient (Beta)', labelpad=10)
ax.set_title('3D Subgroup Analysis: Urban Effect by Gender and Age Group', pad=20)
ax.view_init(elev=30, azim=-80)

plt.savefig('Fig3_3D_Subgroup_Analysis.png', dpi=300, bbox_inches='tight')
plt.show()