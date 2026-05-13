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

def get_max_m1(target_count, masses):
    """从 masses 中随机抽取 target_count 个质量，返回最大值"""
    idx = np.random.randint(len(masses), size=target_count)
    return np.max(masses[idx])

# 参数设置
N = 20000                     # 每个 target_count 重复次数
target_counts = [10, 50, 150, 500, 1000]
colors = plt.cm.viridis(np.linspace(0, 0.9, len(target_counts)))  # 不同颜色

# 存储每个 target_count 对应的 max_m1 样本
samples = {}

for i, tc in enumerate(target_counts):
    max_vals = []
    for _ in tqdm(range(N), desc=f"target_count={tc}"):
        max_vals.append(get_max_m1(tc, restricted_masses))
    samples[tc] = np.array(max_vals)

# 确定绘图 x 轴范围（同时考虑最大值样本和原始总质量分布）
all_max_vals = np.concatenate(list(samples.values()))
x_min_max, x_max_max = np.percentile(all_max_vals, [0.5, 99.5])
x_min_obs, x_max_obs = np.percentile(restricted_masses, [0.5, 99.5])
x_min = min(x_min_max, x_min_obs)
x_max = max(x_max_max, x_max_obs)
x_grid = np.linspace(x_min, x_max, 500)

# ================= 图1：对数 y 轴，并限制 y ≥ 1e-6 =================
fig1, ax1 = plt.subplots(figsize=(12, 7))

# 绘制不同样本量下的最大值分布（取消填充，因为对数坐标下无法从0开始填充）
for tc, vals in samples.items():
    kde = gaussian_kde(vals, bw_method='scott')
    density = kde(x_grid)
    ax1.plot(x_grid, density, linewidth=2.5, color=colors[target_counts.index(tc)],
             label=f'N_events = {tc}')

# 绘制可观测总质量本身的分布（即 restricted_masses 的 KDE）
kde_obs = gaussian_kde(restricted_masses, bw_method='scott')
density_obs = kde_obs(x_grid)
ax1.plot(x_grid, density_obs, 'k--', linewidth=2.5, label='Observed $m_{\\mathrm{tot}}$ distribution')

# 设置对数 y 轴，并限制显示范围 ≥ 1e-6
ax1.set_yscale('log')
ax1.set_ylim(bottom=1e-6,top=1e-1)


ax1.set_xlabel(r'Maximum $m_{\mathrm{tot}}$ in SNR>8 events ($M_\odot$)', fontsize=14)
ax1.set_ylabel('Probability density (log scale)', fontsize=14)
ax1.set_title(r'Distribution of the maximum $m_{\mathrm{tot}}$ for different sample sizes', fontsize=16, pad=15)
ax1.legend(title='Sample size', title_fontsize=12, frameon=True, fancybox=True, shadow=True)
ax1.grid(True, linestyle='--', alpha=0.6, which='both')  # 主次网格都显示

# GW231123 事件的总质量及误差（单位：M_sun）
# 请用户根据实际数据修改以下值
gw_event_mtot = 236  # 示例值
gw_event_mtot_err_low = 47
gw_event_mtot_err_high = 30

ax1.errorbar(x=gw_event_mtot, y=0.05, xerr=[[gw_event_mtot_err_low], [gw_event_mtot_err_high]], 
             fmt='o', color='red', capsize=5, capthick=2, markersize=8, 
             label='GW231123 $m_{\\mathrm{tot}}$')
# 由于y轴是对数，y位置可以选择一个固定值如1e-2，但需要确保在y轴范围内。最好动态取y轴上限的某个比例。

plt.tight_layout()
os.makedirs('total_mass_distribution_data', exist_ok=True)
plt.savefig('total_mass_distribution_data/max_total_mass_comparison_SNR>8_logy.png', dpi=300, bbox_inches='tight')
plt.show()