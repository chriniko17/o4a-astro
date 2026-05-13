import numpy as np
import h5py
import pandas as pd
from popsummary.popresult import PopulationResult

# 1. 加载文件
filename = "data_release/BBHMassSpinRedshift_BrokenPowerLawTwoPeaks_GaussianComponentSpins_PowerLawRedshift.h5"
result = PopulationResult(fname=filename)

# 2. 获取参数名称
event_parameters = result.get_metadata('event_parameters')
param_list = event_parameters.tolist()

# 获取计算 chi_eff 所需的参数索引
idx_mass1 = param_list.index('mass_1')
idx_mass_ratio = param_list.index('mass_ratio')
idx_a1 = param_list.index('a_1')
idx_a2 = param_list.index('a_2')
idx_cos_tilt1 = param_list.index('cos_tilt_1')
idx_cos_tilt2 = param_list.index('cos_tilt_2')

# 3. 读取重加权事件样本
with h5py.File(filename, 'r') as f:
    if 'posterior/reweighted_event_samples' in f:
        samples = f['posterior/reweighted_event_samples'][:]
    else:
        samples = f['reweighted_event_samples'][:]

samples = np.squeeze(samples)
n_events, n_draws, n_params = samples.shape

# 4. 获取事件名称
events = result.get_metadata('events')

# ========== 提取所需参数 ==========
mass1 = samples[:, :, idx_mass1]          # (n_events, n_draws)
mass_ratio = samples[:, :, idx_mass_ratio]
a1 = samples[:, :, idx_a1]
a2 = samples[:, :, idx_a2]
cos_tilt1 = samples[:, :, idx_cos_tilt1]
cos_tilt2 = samples[:, :, idx_cos_tilt2]

# 计算 m2 和 chi_eff
m2 = mass_ratio * mass1
chi1z = a1 * cos_tilt1
chi2z = a2 * cos_tilt2
chi_eff = (mass1 * chi1z + m2 * chi2z) / (mass1 + m2)   # (n_events, n_draws)

# ========== 准备存储偏差的数组 ==========
chi_eff_deviations = np.zeros((n_events, n_draws), dtype=float)   # 每个样本与事件均值的差

# 存储每个事件的均值
event_chi_eff_medians = []

# 5. 遍历每个事件，计算均值和偏差
for i in range(n_events):
    chi_eff_event = chi_eff[i, :]          # 该事件的所有后验样本
    median_chi_eff = np.median(chi_eff_event)  # 标量均值

    # 计算每个样本相对于均值的偏差
    deviation = chi_eff_event - median_chi_eff
    chi_eff_deviations[i, :] = deviation

    # 保存该事件的 chi_eff 均值
    event_chi_eff_medians.append({
        'event': str(events[i]),
        'chi_eff_mean': float(median_chi_eff)
    })

# 6. 保存均值 CSV
df = pd.DataFrame(event_chi_eff_medians)
df.to_csv('event_chi_eff_medians.csv', index=False)
print("chi_eff 中位数已保存至 event_chi_eff_medians.csv")

# 7. 保存偏差数组（每个样本与对应事件均值的差）
np.save('event_chi_eff_deviations.npy', chi_eff_deviations)
print(f"chi_eff 偏差数组已保存至 event_chi_eff_deviations.npy，形状 {chi_eff_deviations.shape}")