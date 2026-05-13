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

# 获取计算 chi_1z 所需的参数索引（只需要 a1 和 cos_tilt1）
idx_a1 = param_list.index('a_1')
idx_cos_tilt1 = param_list.index('cos_tilt_1')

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
a1 = samples[:, :, idx_a1]               # (n_events, n_draws)
cos_tilt1 = samples[:, :, idx_cos_tilt1]

# 计算 chi_1z
chi1z = a1 * cos_tilt1                   # (n_events, n_draws)

# ========== 准备存储偏差的数组 ==========
chi1z_deviations = np.zeros((n_events, n_draws), dtype=float)   # 每个样本与事件中位数的差

# 存储每个事件的 chi1z 中位数
event_chi1z_medians = []

# 5. 遍历每个事件，计算中位数和偏差
for i in range(n_events):
    chi1z_event = chi1z[i, :]            # 该事件的所有后验样本
    median_chi1z = np.median(chi1z_event)  # 标量中位数

    # 计算每个样本相对于中位数的偏差
    deviation = chi1z_event - median_chi1z
    chi1z_deviations[i, :] = deviation

    # 保存该事件的 chi1z 中位数
    event_chi1z_medians.append({
        'event': str(events[i]),
        'chi1z_median': float(median_chi1z)
    })

# 6. 保存中位数 CSV
df = pd.DataFrame(event_chi1z_medians)
df.to_csv('event_chi1z_medians.csv', index=False)
print("chi1z 中位数已保存至 event_chi1z_medians.csv")

# 7. 保存偏差数组（每个样本与对应事件中位数的差）
np.save('event_chi1z_deviations.npy', chi1z_deviations)
print(f"chi1z 偏差数组已保存至 event_chi_1z_deviations.npy，形状 {chi1z_deviations.shape}")