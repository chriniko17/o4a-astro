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

# 加载数据并提取 chi_eff
events = np.load('successful_events_SNR_gt_8.npy', allow_pickle=True).item()
chi_eff = events["chi_eff"]

def get_max_chi_eff(target_count, chi_eff_array):
    """从 chi_eff_array 中随机抽取 target_count 个值，返回最大值"""
    idx = np.random.randint(len(chi_eff_array), size=target_count)
    return np.max(chi_eff_array[idx])

# 参数设置
N = 20000                     # 每个 target_count 重复次数
target_counts = [10, 50, 150, 500, 1000]
colors = plt.cm.viridis(np.linspace(0, 0.9, len(target_counts)))  # 不同颜色

# 存储每个 target_count 对应的 max_chi_eff 样本
samples = {}

for i, tc in enumerate(target_counts):
    max_vals = []
    for _ in tqdm(range(N), desc=f"target_count={tc}"):
        max_vals.append(get_max_chi_eff(tc, chi_eff))
    samples[tc] = np.array(max_vals)

# 确定绘图 x 轴范围（同时考虑最大值样本和原始 chi_eff 分布）
all_max_vals = np.concatenate(list(samples.values()))
x_min_max, x_max_max = np.percentile(all_max_vals, [0.5, 99.5])
x_min_obs, x_max_obs = np.percentile(chi_eff, [0.5, 99.5])
x_min = min(x_min_max, x_min_obs)
x_max = max(x_max_max, x_max_obs)
x_grid = np.linspace(x_min, x_max, 500)

# ================= 图1：对数 y 轴，并限制 y ≥ 1e-6 =================
fig1, ax1 = plt.subplots(figsize=(12, 7))

# 绘制不同样本量下的最大值分布
for tc, vals in samples.items():
    kde = gaussian_kde(vals, bw_method='scott')
    density = kde(x_grid)
    ax1.plot(x_grid, density, linewidth=2.5, color=colors[target_counts.index(tc)],
             label=f'N_events = {tc}')

# 绘制可观测 chi_eff 本身的分布
kde_obs = gaussian_kde(chi_eff, bw_method='scott')
density_obs = kde_obs(x_grid)
ax1.plot(x_grid, density_obs, 'k--', linewidth=2.5, label='Observed $\\chi_{\\mathrm{eff}}$ distribution')

# 设置对数 y 轴，并限制显示范围 ≥ 1e-6
#ax1.set_yscale('log')
ax1.set_ylim(bottom=1e-2,top=1e1)

ax1.set_xlabel(r'Maximum $\chi_{\mathrm{eff}}$ in SNR>8 events', fontsize=14)
ax1.set_ylabel('Probability density (log scale)', fontsize=14)
ax1.set_title(r'Distribution of the maximum $\chi_{\mathrm{eff}}$ for different sample sizes', fontsize=16, pad=15)
ax1.legend(title='Sample size', title_fontsize=12, frameon=True, fancybox=True, shadow=True)
ax1.grid(True, linestyle='--', alpha=0.6, which='both')

# 如果有具体观测事件的 chi_eff 值（例如 GW231123），可以取消注释并填入数值
gw_event_chi_eff = 0.49
gw_event_chi_eff_err_low = 0.07
gw_event_chi_eff_err_high = 0.06
ax1.errorbar(x=gw_event_chi_eff, y=8.5, xerr=[[gw_event_chi_eff_err_low], [gw_event_chi_eff_err_high]],
              fmt='o', color='red', capsize=5, capthick=2, markersize=8,
             label='GW241011 $\\chi_{\\mathrm{eff}}$')

plt.tight_layout()
os.makedirs('chi_eff_distribution_data', exist_ok=True)
plt.savefig('chi_eff_distribution_data/max_chi_eff_comparison_SNR>8_logy.png', dpi=300, bbox_inches='tight')
plt.show()