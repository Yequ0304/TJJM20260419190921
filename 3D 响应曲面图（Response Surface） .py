# -*- coding: utf-8 -*-
"""
Created on Tue May  5 02:00:00 2026

@author: admin
"""

from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import numpy as np

# 模拟数据：教育年限 0-15，收入 0-10（标准化）
x = np.linspace(0, 15, 30)  # 教育年限
y = np.linspace(0, 10, 30)  # 收入
x, y = np.meshgrid(x, y)

# 模拟一个二元函数：知晓概率 = f(教育, 收入)
# 你可以替换为模型预测的 margin 值
z = 0.2 + 0.05 * x + 0.03 * y - 0.001 * x**2 + 0.002 * x * y

fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

# 绘制曲面
surf = ax.plot_surface(x, y, z, cmap='viridis', edgecolor='none', alpha=0.9)

ax.set_xlabel('Education Years')
ax.set_ylabel('Family Income (Scaled)')
ax.set_zlabel('Predicted Probability of Awareness')
ax.set_title('3D Response Surface: Education & Income on Hypertension Awareness')

# 添加颜色条
fig.colorbar(surf, shrink=0.5, aspect=10)

plt.savefig('Advanced_3D_Response_Surface.png', dpi=300)
plt.show()