# -*- coding: utf-8 -*-
"""
Created on Tue May  5 02:00:59 2026

@author: admin
"""
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import numpy as np
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# 起点：农村 vs 城市 在 (知晓, 治疗, 控制) 空间的座标
# 格式: (x, y, z, dx, dy, dz)
# 农村：知晓低，治疗/控制尚可 -> 向量向上（治疗）和侧向（控制）
# 城市：知晓高，治疗/控制尚可
data = [
    [0.6, 0.4, 0.3, 0.1, 0.1, 0.05],  # 农村起点 + 向量
    [0.8, 0.4, 0.3, 0.05, 0.1, 0.05]  # 城市起点 + 向量
]

for x, y, z, dx, dy, dz in data:
    ax.quiver(x, y, z, dx, dy, dz, arrow_length_ratio=0.2, 
              color='red' if x < 0.7 else 'blue', lw=2)

ax.set_xlabel('Awareness Rate')
ax.set_ylabel('Treatment Rate')
ax.set_zlabel('Control Rate')
ax.set_title('3D Flow Vectors: Rural vs Urban Hypertension Management Progression')

plt.savefig('Advanced_3D_Flow_Vectors.png', dpi=300)
plt.show()