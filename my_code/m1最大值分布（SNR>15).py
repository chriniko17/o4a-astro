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

# 加载成功事件的质量数据
restricted_masses = np.load('m1_distribution_data/successful_masses_SNR>15.npy')

def get_max_m1(target_count, masses):
    """从 masses 中随机抽取 target_count 个质量，返回最大值"""
    idx = np.random.randint(len(masses), size=target_count)
    return np.max(masses[idx])

# 参数设置
N = 2000                     # 每个 target_count 重复次数
target_counts = [10, 100, 150, 500, 1000]
colors = plt.cm.viridis(np.linspace(0, 0.9, len(target_counts)))  # 不同颜色

# 存储每个 target_count 对应的 max_m1 样本
samples = {}

for i, tc in enumerate(target_counts):
    max_vals = []
    np.random.seed(42 + i)          # 固定随机种子，保证可重复性
    for _ in tqdm(range(N), desc=f"target_count={tc}"):
        max_vals.append(get_max_m1(tc, restricted_masses))
    samples[tc] = np.array(max_vals)

# 确定所有样本的 x 轴范围（去除两端极端值，使曲线更集中）
all_vals = np.concatenate(list(samples.values()))
x_min, x_max = np.percentile(all_vals, [0.5, 99.5])
x_grid = np.linspace(x_min, x_max, 500)

# ================= 图1：线性 y 轴 =================
fig1, ax1 = plt.subplots(figsize=(12, 7))

for tc, vals in samples.items():
    kde = gaussian_kde(vals, bw_method='scott')
    density = kde(x_grid)
    ax1.plot(x_grid, density, linewidth=2.5, color=colors[target_counts.index(tc)],
             label=f'N_events = {tc}')
    ax1.fill_between(x_grid, 0, density, alpha=0.1, color=colors[target_counts.index(tc)])

ax1.set_xlabel(r'Maximum $m_1$ in SNR>15 events ($M_\odot$)', fontsize=14)
ax1.set_ylabel('Probability density', fontsize=14)
ax1.set_title(r'Distribution of the maximum $m_1$ for different sample sizes', fontsize=16, pad=15)
ax1.legend(title='Sample size', title_fontsize=12, frameon=True, fancybox=True, shadow=True)
ax1.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
os.makedirs('m1_distribution_data', exist_ok=True)
plt.savefig('m1_distribution_data/max_m1_comparison_SNR>15.png', dpi=300, bbox_inches='tight')
plt.show()
