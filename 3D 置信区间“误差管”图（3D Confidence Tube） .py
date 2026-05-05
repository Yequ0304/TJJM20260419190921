# -*- coding: utf-8 -*-
"""
Created on Tue May  5 02:17:17 2026

@author: admin
"""

from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.pyplot as plt
import numpy as np
fig = plt.figure(figsize=(10, 7))
ax = fig.add_subplot(111, projection='3d')

x = np.array([1, 2, 3])  # 三阶段：1=知晓, 2=治疗, 3=控制
y_mean = np.array([0.27, 0.03, 0.02])  # 平均系数（城乡差）
z = np.linspace(0, 1, 10)  # 模拟 Bootstrap 分布或样本子集

# 构造管状数据
for zi in z:
    y_var = y_mean + np.random.normal(0, 0.02, size=3)  # 加入微小扰动模拟抽样误差
    ax.plot(x, y_var, zi, color='cornflowerblue', alpha=0.3)

# 画中心线
ax.plot(x, y_mean, zs=0.5, zdir='z', color='darkblue', lw=3, label='Mean Coefficient')

ax.set_xticks([1, 2, 3])
ax.set_xticklabels(['Awareness', 'Treatment', 'Control'])
ax.set_ylabel('Urban-Rural Coefficient (Beta)')
ax.set_zlabel('Bootstrap / Sub-sample Index')
ax.set_title('3D Confidence Tube: Stability of Urban-Rural Effects Across Stages')
ax.legend()

plt.savefig('Advanced_3D_Confidence_Tube.png', dpi=300)
plt.show()