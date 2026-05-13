import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde
from tqdm import tqdm
import os

# 设置 matplotlib 全局样式
plt.style.use('seaborn-v0_8-darkgrid')
plt.rcParams['font.serif'] = ['DejaVu Serif', 'Liberation Serif', 'Times New Roman']
plt.rcParams['font.family'] = 'serif'
plt.rcParams['mathtext.fontset'] = 'stix'
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['legend.fontsize'] = 10
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10

# 加载数据并提取 mass_ratio
events = np.load('successful_events_SNR_gt_8.npy', allow_pickle=True).item()
mass_ratio_inv = events["mass_ratio"]       # 注意：你的数据文件中键名应为 "mass_ratio"
mass_ratio=1.0/mass_ratio_inv

def get_max_mass_ratio(target_count, mass_ratio_array):
    """从 mass_ratio_array 中随机抽取 target_count 个值，返回最大值"""
    idx = np.random.randint(len(mass_ratio_array), size=target_count)
    return np.max(mass_ratio_array[idx])

# 参数设置
N = 20000                     # 每个 target_count 重复次数
target_counts = [10, 50, 150, 500, 1000]
colors = plt.cm.viridis(np.linspace(0, 0.9, len(target_counts)))

# 存储每个 target_count 对应的 max_mass_ratio 样本
samples = {}

for i, tc in enumerate(target_counts):
    max_vals = []
    for _ in tqdm(range(N), desc=f"target_count={tc}"):
        max_vals.append(get_max_mass_ratio(tc, mass_ratio))
    samples[tc] = np.array(max_vals)

# 确定绘图 x 轴范围（同时考虑最大值样本和原始 mass_ratio 分布）
all_max_vals = np.concatenate(list(samples.values()))
x_min_max, x_max_max = np.percentile(all_max_vals, [0.5, 99.5])
x_min_obs, x_max_obs = np.percentile(mass_ratio, [0.5, 99.5])
x_min = min(x_min_max, x_min_obs)
x_max = max(x_max_max, x_max_obs)
# 对于质量比，通常不会低于0，可适当收紧下界
x_min = max(0, x_min - 0.05)
x_max = min(1.0, x_max + 0.05) if x_max <= 1.0 else x_max
x_grid = np.linspace(x_min, x_max, 500)

# ================= 图1：对数 y 轴 =================
fig1, ax1 = plt.subplots(figsize=(12, 7))

# 绘制不同样本量下的最大值分布
for tc, vals in samples.items():
    kde = gaussian_kde(vals, bw_method='scott')
    density = kde(x_grid)
    ax1.plot(x_grid, density, linewidth=2.5, color=colors[target_counts.index(tc)],
             label=f'N_events = {tc}')

# 绘制可观测 mass_ratio 本身的分布
kde_obs = gaussian_kde(mass_ratio, bw_method='scott')
density_obs = kde_obs(x_grid)
ax1.plot(x_grid, density_obs, 'k--', linewidth=2.5, label='Observed $q$ distribution')

ax1.set_yscale('log')
ax1.set_ylim(bottom=1e-2, top=1e1)   # 根据实际密度调整

ax1.set_xlabel(r'Maximum mass ratio $q$ in SNR>8 events', fontsize=14)
ax1.set_ylabel('Probability density (log scale)', fontsize=14)
ax1.set_title(r'Distribution of the maximum mass ratio $q$ for different sample sizes', fontsize=16, pad=15)
ax1.legend(title='Sample size', title_fontsize=12, frameon=True, fancybox=True, shadow=True)
ax1.grid(True, linestyle='--', alpha=0.6, which='both')

# 若需要标注某个具体事件的 q 值示例，可解除以下注释
# gw_event_mass_ratio = 0.12
# gw_event_mass_ratio_err_low = 0.02
# gw_event_mass_ratio_err_high = 0.02
# ax1.errorbar(x=gw_event_mass_ratio, y=0.05,
#              xerr=[[gw_event_mass_ratio_err_low], [gw_event_mass_ratio_err_high]],
#              fmt='o', color='red', capsize=5, capthick=2, markersize=8,
#              label='GW230529 $q$')

plt.tight_layout()
os.makedirs('mass_ratio_distribution_data', exist_ok=True)
plt.savefig('mass_ratio_distribution_data/max_mass_ratio_comparison_SNR>8_logy.png', dpi=300, bbox_inches='tight')
plt.show()