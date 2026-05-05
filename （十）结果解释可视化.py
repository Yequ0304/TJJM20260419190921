d# -*- coding: utf-8 -*-
"""
Created on Mon May  4 02:42:58 2026

@author: admin
"""

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# ===============================
# 1. 设置全局样式（Publication Ready）
# ===============================
plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False
plt.style.use('seaborn-v0_8-whitegrid')

# ===============================
# 2. 您刚才得到的结果数据
# ===============================
OR = 1.4514
AME = 0.0142  # 1.42 percentage points
CI = -0.1080
Delta = -0.0098 # -0.98 percentage points

 # ===============================
# 3. 创建 3D Figure
# ===============================
fig = plt.figure(figsize=(18, 6))

# --- Panel A: 3D Bar Chart for OR & AME ---
ax1 = fig.add_subplot(131, projection='3d')

x_A = np.arange(2)
y_A = np.zeros(2)
z_A = np.zeros(2)
dx = np.ones(2) * 0.5
dy = np.ones(2) * 0.5
dz_A = [OR, AME * 100]  # Scale AME to similar magnitude for visualization

ax1.bar3d(x_A, y_A, z_A, dx, dy, dz_A, color=['#7E9AC1', '#A89B9D'], shade=True)
ax1.set_xticks([0.25, 1.25])
ax1.set_xticklabels(['OR\n(Odds Ratio)', 'AME\n(% Points)'])
ax1.set_yticks([])
ax1.set_zlabel('Effect Size', fontsize=10)
ax1.set_title('A. Urban-Rural Disparity', fontsize=12, pad=15)
ax1.set_zlim(0, max(dz_A) * 1.2)


# --- Panel B: 3D Plane for CI ---
ax2 = fig.add_subplot(132, projection='3d')

x_B = np.linspace(-0.2, 0.2, 10)
y_B = np.linspace(0, 1, 10)
X_B, Y_B = np.meshgrid(x_B, y_B)
Z_B = X_B  # The plane represents the CI value

ax2.plot_surface(X_B, Y_B, Z_B, color='#7E9AC1', alpha=0.6, edgecolor='none')
# Highlight the actual CI value
ax2.scatter([CI], [0.5], [CI], color='red', s=200, label=f'CI = {CI:.4f}')
ax2.plot([CI, CI], [0.5, 0.5], [0, CI], color='red', linestyle='--', linewidth=2)

ax2.set_xlabel('Concentration Index (CI)', fontsize=10)
ax2.set_yticks([])
ax2.set_zlabel('CI Value', fontsize=10)
ax2.set_title('B. Equity Assessment', fontsize=12, pad=15)
ax2.legend()


# --- Panel C: 3D Arrow for Policy Simulation ---
ax3 = fig.add_subplot(133, projection='3d')

# Start point
x_start, y_start, z_start = 0, 0, 0
# Direction vector
u, v, w = Delta * 100, 0, abs(Delta * 100) # Use absolute for visual length

ax3.quiver(x_start, y_start, z_start, u, v, w, color='#A89B9D', arrow_length_ratio=0.2, linewidth=5, label='Δ = -0.98%')
ax3.scatter([0], [0], [0], color='black', s=100)
ax3.text(0, 0, 0, "Baseline", fontsize=9)

ax3.set_xlabel('Change in Awareness (%)', fontsize=10)
ax3.set_yticks([])
ax3.set_zlabel('Magnitude', fontsize=10)
ax3.set_title('C. Policy Simulation (Education)', fontsize=12, pad=15)
ax3.set_xlim(-2, 1)
ax3.set_zlim(0, 1.5)


# ===============================
# 4. Final Layout Adjustment
# ===============================
plt.tight_layout()
plt.show()

# Optional: Save the figure
# fig.savefig(r"D:\aaaaa52\figures\3D_analysis_figure.png", dpi=300, bbox_inches='tight')