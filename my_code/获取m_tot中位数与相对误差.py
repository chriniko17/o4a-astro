import os
import numpy as np
import h5py
import pandas as pd
from popsummary.popresult import PopulationResult

# 创建输出文件夹
output_dir = "total_mass_distribution_data"
os.makedirs(output_dir, exist_ok=True)

# 1. 加载文件
filename = "data_release/BBHMassSpinRedshift_BrokenPowerLawTwoPeaks_GaussianComponentSpins_PowerLawRedshift.h5"
result = PopulationResult(fname=filename)

# 2. 获取参数名称
event_parameters = result.get_metadata('event_parameters')
param_list = event_parameters.tolist()
try:
    idx_m1 = param_list.index('mass_1')
    idx_q = param_list.index('mass_ratio')
except ValueError:
    try:
        idx_m1 = param_list.index('m1_source')
        idx_q = param_list.index('mass_ratio')
    except ValueError:
        print("可用的参数名:", param_list)
        raise KeyError("未找到质量参数")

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

# 存储结果
ratios = np.zeros((n_events, n_draws), dtype=float)
results = []

# 5. 主循环
for i in range(n_events):
    m1 = samples[i, :, idx_m1]
    q = samples[i, :, idx_q]
    total_mass = m1 * (1 + q)
    
    median = np.median(total_mass)
    lower = np.percentile(total_mass, 5)
    upper = np.percentile(total_mass, 95)
    
    # 计算误差（非对称）
    err_minus = median - lower   # 下偏差的绝对值
    err_plus = upper - median    # 上偏差的绝对值
    
    # 格式化为 median_{-err_minus}^{+err_plus}
    total_mass_str = f"{median:.3f}_{{-{err_minus:.3f}}}^{{+{err_plus:.3f}}}"
    
    ratio = total_mass / median
    ratios[i, :] = ratio
    
    results.append({
        'event': str(events[i]),
        'total_mass_median_ci': total_mass_str   # 新列，格式如 "30.5_{-1.2}^{+2.3}"
    })

# 6. 保存 CSV（含新格式列）
df = pd.DataFrame(results)
csv_path = os.path.join(output_dir, 'event_total_mass_medians.csv')
df.to_csv(csv_path, index=False)
print(f"已保存至 {csv_path}")

# 7. 保存比例数组
npy_path = os.path.join(output_dir, 'event_ratios_total_mass.npy')
np.save(npy_path, ratios)
print(f"比例数组已保存至 {npy_path}，形状 {ratios.shape}")