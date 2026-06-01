# -*- coding: utf-8 -*-
"""
Created on Thu May 21 17:36:17 2026

@author: lucky
"""

import numpy as np
import matplotlib.pyplot as plt

plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei']  
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 14
# 参数
beta = 1.4
N_ref = 6500
DOD_ref = 0.80
r_cal = 0.08
n_cycle = 1

dod = np.linspace(0.05, 1.0, 500)
N_max = N_ref * (DOD_ref / dod) ** beta

print(f"DOD=0.80 时 N_max = {N_ref * (DOD_ref/0.80)**beta:.0f} 次")
print(f"DOD=0.80 时综合寿命 = {1/(((1/N_ref) + r_cal/365)*365):.1f} 年")

fig, ax1 = plt.subplots(figsize=(7, 5))

ax1.plot(dod, N_max / 1e4, '-k', linewidth=2)
ax1.set_xlabel('放电深度 $DOD$', fontsize=16)
ax1.set_ylabel('循环寿命 $N_{max}$ / $10^4$', fontsize=16)
ax1.set_xlim(0, 1.0)
ax1.set_ylim(0, 15)
ax1.tick_params(axis='both', labelsize=14)
ax1.grid(True, linestyle='--', alpha=0.4)

plt.tight_layout()
plt.savefig('cycle_life.png', dpi=150)
plt.show()