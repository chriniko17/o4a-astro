import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from tqdm import tqdm
import os

# 设置 matplotlib 全局样式（美化）
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['font.serif'] = ['DejaVu Serif', 'Liberation Serif', 'Times New Roman']
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10

# 加载数据（SNR>8 事件的总质量数组）
restricted_masses = np.load('total_mass_distribution_data/total_masses_SNR>8.npy')
error_ratios = np.load("total_mass_distribution_data/event_ratios_total_mass.npy")
l1, l2 = error_ratios.shape[0], error_ratios.shape[1]

# 参数设置
N = 2000                    # 每个 N_obs 重复次数
N_obs_list = [1, 10, 50, 150, 500, 1000]   # 加入 1
colors = plt.cm.viridis(np.linspace(0, 0.9, len(N_obs_list)))  # 不同颜色（仅用于非1曲线）

samples = {}

# 存储每个 N_obs 下的 max_true 和 max_measure 列表
for n_obs in N_obs_list:
    samples[n_obs] = {'true': [], 'measure': []}

# 主循环
for n_obs in N_obs_list:
    for _ in tqdm(range(N), desc=f"N_obs={n_obs}"):
        masses = np.random.choice(restricted_masses, size=n_obs)
        ratios = error_ratios[np.random.randint(0, l1, size=n_obs),
                              np.random.randint(0, l2, size=n_obs)]
        measured = masses * ratios
        
        max_true = np.max(masses) if n_obs > 0 else 0
        max_measure = np.max(measured) if n_obs > 0 else 0
        
        samples[n_obs]['true'].append(max_true)
        samples[n_obs]['measure'].append(max_measure)

# ========== 绘制散点图 ==========
plt.figure(figsize=(9, 7))

for idx, n_obs in enumerate(N_obs_list):
    true_vals = samples[n_obs]['true']
    meas_vals = samples[n_obs]['measure']
    plt.scatter(true_vals, meas_vals, 
                s=1, alpha=0.4, 
                color=colors[idx], 
                label=f'N_obs = {n_obs}')

# 添加参考线（y=x，表示完全无偏）
min_val = min(min(samples[n_obs]['true']) for n_obs in N_obs_list)
max_val = max(max(samples[n_obs]['true']) for n_obs in N_obs_list)
plt.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1, alpha=0.7, label='y=x (ideal)')

plt.xlabel('Max True Mass ($M_\\odot$)')
plt.ylabel('Max Measured Mass ($M_\\odot$)')
plt.title('Scatter Plot of Max Measured vs Max True Mass for Different N_obs')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('total_mass_distribution_data/scatter_max_mass_compare.png', dpi=300)
plt.show()

# ========== 计算差值并绘制 CDF（横坐标以 40 M☉ 为单位） ==========
diffs = {}

for n_obs in N_obs_list:
    true_vals = np.array(samples[n_obs]['true'])
    meas_vals = np.array(samples[n_obs]['measure'])
    diff = meas_vals - true_vals          # 原始差值，单位：M☉
    diffs[n_obs] = diff

plt.figure(figsize=(10, 6))

for idx, n_obs in enumerate(N_obs_list):
    diff = diffs[n_obs]
    diff_scaled = diff / 40.0
    sorted_diff = np.sort(diff_scaled)
    cdf = np.arange(1, len(sorted_diff) + 1) / len(sorted_diff)
    
    # 为 N_obs = 1 设置特殊样式：细灰色线
    if n_obs == 1:
        plt.plot(sorted_diff, cdf, 
                 color='gray', linewidth=1, linestyle='-', 
                 label=f'N_obs = {n_obs}')
    else:
        plt.plot(sorted_diff, cdf, 
                 color=colors[idx], linewidth=2, 
                 label=f'N_obs = {n_obs}')

# 辅助线
plt.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5, label='x=0 (no bias)')
plt.axhline(y=0.5, color='gray', linestyle=':', linewidth=1, alpha=0.5, label='Median')

plt.xlabel('Difference (Max Measured - Max True) / (40 $M_\\odot$)', fontsize=12)
plt.ylabel('Cumulative Probability', fontsize=12)
plt.title('CDF of Scaled Difference for Different N_obs', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('total_mass_distribution_data/cdf_difference_max_mass_scaled_40Msun.png', dpi=300)
plt.show()