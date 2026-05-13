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

events = np.load('successful_events_SNR_gt_8.npy', allow_pickle=True).item()
chi_eff = events["chi_eff"]
deviations = np.load("chi_eff_distribution_data/event_chi_eff_deviations.npy")
l1, l2 = deviations.shape[0], deviations.shape[1]

# 参数设置
N = 2000                    # 每个 N_obs 重复次数
N_obs_list = [10, 50, 150, 500, 1000]   # 观测数列表
colors = plt.cm.viridis(np.linspace(0, 0.9, len(N_obs_list)))  # 不同颜色

samples = {}

# 存储每个 N_obs 下的 min_true 和 min_measure 列表
for n_obs in N_obs_list:
    samples[n_obs] = {'true': [], 'measure': []}  # 每个 n_obs 对应两个空列表

# 主循环：计算极小值
for n_obs in N_obs_list:
    for _ in tqdm(range(N), desc=f"N_obs={n_obs}"):
        chi = np.random.choice(chi_eff, size=n_obs)
        dev = deviations[np.random.randint(0, l1, size=n_obs),
                         np.random.randint(0, l2, size=n_obs)]
        measured = chi + dev
        
        min_true = np.min(chi)
        min_measure = np.min(measured)
        
        # 存储
        samples[n_obs]['true'].append(min_true)
        samples[n_obs]['measure'].append(min_measure)

# ========== 绘制散点图 ==========
plt.figure(figsize=(9, 7))

for idx, n_obs in enumerate(N_obs_list):
    true_vals = samples[n_obs]['true']
    meas_vals = samples[n_obs]['measure']
    plt.scatter(true_vals, meas_vals, 
                s=10, alpha=0.5,
                color=colors[idx], 
                label=f'N_obs = {n_obs}')

# 添加参考线（y=x，表示完全无偏）
min_val = min(min(samples[n_obs]['true']) for n_obs in N_obs_list)
max_val = max(max(samples[n_obs]['true']) for n_obs in N_obs_list)
plt.plot([min_val, max_val], [min_val, max_val], 'k--', linewidth=1, alpha=0.7, label='y=x (ideal)')

plt.xlabel('Min True Chi_eff')
plt.ylabel('Min Measured Chi_eff')
plt.title('Scatter Plot of Min Measured vs Min True Chi_eff for Different N_obs')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('chi_eff_distribution_data/scatter_min_chi_eff_compare.png', dpi=300)
plt.show()

# ========== 计算差值并绘制 CDF（横坐标以 0.07 为单位） ==========
diffs = {}

for n_obs in N_obs_list:
    true_vals = np.array(samples[n_obs]['true'])
    meas_vals = np.array(samples[n_obs]['measure'])
    diff = meas_vals - true_vals          # 原始差值（测量极小值 - 真极小值）
    diffs[n_obs] = diff

plt.figure(figsize=(10, 6))

for idx, n_obs in enumerate(N_obs_list):
    diff = diffs[n_obs]                     
    diff_scaled = diff / 0.20            
    sorted_diff = np.sort(diff_scaled)    # 排序
    cdf = np.arange(1, len(sorted_diff) + 1) / len(sorted_diff)   # 经验 CDF
    
    plt.plot(sorted_diff, cdf, 
             color=colors[idx], 
             linewidth=4,
             label=f'N_obs = {n_obs}')

# 辅助线
plt.axvline(x=0, color='black', linestyle='--', linewidth=1, alpha=0.5, label='x=0 (no bias)')

plt.xlabel('(min_measured - min_true) / sigma_chi_eff', fontsize=12)
plt.ylabel('Cumulative Probability', fontsize=12)
plt.title('CDF of Scaled Difference (Min Chi_eff) for Different N_obs', fontsize=14)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('chi_eff_distribution_data/scatter_min_chi_eff_compare_cdf.png', dpi=300)
plt.show()

# ========== 补充：计算 N_obs=150 时，横坐标为 1 和 3 对应的 CDF 值 ==========
if 150 in N_obs_list:
    diff_150 = diffs[150]
    diff_scaled_150 = diff_150 / 0.20
    cdf_at_minus_1 = np.mean(diff_scaled_150 <= -1)   # P(差值_scaled ≤ 1)
    cdf_at_minus_3 = np.mean(diff_scaled_150 <= -1.4)   # P(差值_scaled ≤ 3)
    print(f"\n当 N_obs = 150 时：")
    print(f"CDF 在横坐标 x = -1 处的纵坐标为：{cdf_at_minus_1:.4f}")
    print(f"CDF 在横坐标 x = -1.4 处的纵坐标为：{cdf_at_minus_3:.4f}")
else:
    print("警告：N_obs=150 不在当前观测数列表中，请检查 N_obs_list 设置。")