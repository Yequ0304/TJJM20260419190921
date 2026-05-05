# -*- coding: utf-8 -*-
"""
Created on Tue May  5 01:45:55 2026

@author: admin
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

stages = ['Awareness', 'Treatment', 'Control']

# 数据：LR统计量, HL-P值, AUC (NaN处理为-1或特定标记)
LR = np.array([71168.54, 1842.31, 1332.99])
HL_P = np.array([1.0, 1.0, 1.0])  # 你的论文后面部分提到HL P=1.0
AUC = np.array([-1, -1, 0.622])  # -1 代表 NaN

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# 散点：x=Stage, y=HL_P, z=LR; 颜色映射AUC
scatter = ax.scatter(np.arange(3), HL_P, LR, 
                     c=AUC, cmap='coolwarm', s=200, edgecolor='black', alpha=0.9)

# 连接成线
ax.plot(np.arange(3), HL_P, LR, color='#34495E', linestyle='-', marker='o', markersize=8)

# 标注
for i in range(3):
    label = f'AUC: {AUC[i]}' if AUC[i]!= -1 else 'AUC: NaN'
    ax.text(i, HL_P[i], LR[i], label, ha='center', va='bottom', fontsize=8)

ax.set_xticks([0, 1, 2])
ax.set_xticklabels(stages)
ax.set_yticks([1.0])
ax.set_yticklabels(['HL P-value = 1.0'])
ax.set_zlabel('Likelihood Ratio (LR)', labelpad=10)
ax.set_title('3D Model Diagnostic Metrics across Three Stages', pad=20)
ax.view_init(elev=15, azim=-60)

fig.colorbar(scatter, label='AUC Value (NaN marked as low)', shrink=0.5, aspect=10)
plt.savefig('Fig4_3D_Model_Diagnostics.png', dpi=300, bbox_inches='tight')
plt.show()