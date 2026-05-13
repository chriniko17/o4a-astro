import numpy as np
import matplotlib.pyplot as plt
import bilby
import h5py
from astropy.cosmology import Planck15 as cosmo
from astropy import units as u
from tqdm import tqdm
import logging
import seaborn as sns
from scipy.stats import gaussian_kde
# 将 bilby 的日志级别设置为 WARNING，忽略 INFO 及以下的信息
bilby.utils.logger.setLevel(logging.WARNING)

# ------------------------------
# 固定参数（全局）
# ------------------------------
outdir = "bilby_injection_plots"
filename = "data_release/BBHMassSpinRedshift_BrokenPowerLawTwoPeaks_GaussianComponentSpins_PowerLawRedshift.h5"
duration = 64
sampling_frequency = 4096
waveform_arguments = {
    'waveform_approximant': 'IMRPhenomPv2',
    'reference_frequency': 50.0,
    'minimum_frequency': 20.0
}
fixed_geocent_time = 10000000

# 波形生成器（只需创建一次）
waveform_generator = bilby.gw.WaveformGenerator(
    duration=duration,
    sampling_frequency=sampling_frequency,
    frequency_domain_source_model=bilby.gw.source.lal_binary_black_hole,
    parameter_conversion=bilby.gw.conversion.convert_to_lal_binary_black_hole_parameters,
    waveform_arguments=waveform_arguments,
)

# 读取注入数据（全局，避免重复读取）
# 修改后的文件读取部分
with h5py.File(filename, 'r') as f:
    inj_data = f['posterior/reweighted_injections'][:]   # 关键：[:] 将数据读入内存
    n_hyper, n_inj, n_params = inj_data.shape[1], inj_data.shape[2], inj_data.shape[3]
    param_names = f.attrs['event_parameters']


def collect_successful_events(total_needed):
    masses = []
    with tqdm(total=total_needed, desc="Collecting successful events") as pbar:
        while len(masses) < total_needed:
            # 随机选择一个超新星族和一个注入事件
            rand_hyper_idx = np.random.randint(0, n_hyper)
            rand_inj_idx = np.random.randint(0, n_inj)
            inj_params_array = inj_data[0, rand_hyper_idx, rand_inj_idx, :]
            injection_params = dict(zip(param_names, inj_params_array))

            masses.append(injection_params["mass_1"])
            pbar.update(1)
    return masses

# 收集 200,000 个成功事件（可根据需要调整）
total_success_needed = 200000
masses_unrestricted = np.array(collect_successful_events(total_success_needed))
masses_snr8 = np.array(np.load('m1_distribution_data/successful_masses_SNR>8.npy'))

sns.set_style("whitegrid")
sns.set_palette("Set2")
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 12

# ------------------------------
# 3. 绘制 KDE 曲线（带填充）
# ------------------------------
fig, ax = plt.subplots(figsize=(10, 6))

# 计算 KDE
kde1 = gaussian_kde(masses_unrestricted)
kde2 = gaussian_kde(masses_snr8)

x_range = np.linspace(min(masses_unrestricted.min(), masses_snr8.min()),
                      max(masses_unrestricted.max(), masses_snr8.max()), 500)

# 绘制填充曲线
ax.fill_between(x_range, kde1(x_range), alpha=0.4, label='No SNR cut')
ax.plot(x_range, kde1(x_range), linewidth=2)

ax.fill_between(x_range, kde2(x_range), alpha=0.4, label='SNR > 8')
ax.plot(x_range, kde2(x_range), linewidth=2)

# 美化细节
ax.set_xlabel('$m_1$ (primary mass) [$M_\\odot$]', fontsize=14)
ax.set_ylabel('Probability density', fontsize=14)
ax.set_title('Distribution of $m_1$ for BBH injections', fontsize=16, pad=15)
ax.legend(fontsize=12, frameon=True, fancybox=True, shadow=True)
ax.grid(True, linestyle='--', alpha=0.5)

# 可选：添加半透明直方图背景
# ax.hist(masses_unrestricted, bins=100, density=True, alpha=0.1, color='gray')

plt.tight_layout()
plt.savefig('m1_distribution_data/m1_distribution_comparison.png', dpi=300)
plt.show()