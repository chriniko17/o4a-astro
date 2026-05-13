import numpy as np
import matplotlib.pyplot as plt
import bilby
import h5py
from astropy.cosmology import Planck15 as cosmo
from astropy import units as u
from tqdm import tqdm
import logging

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

# ------------------------------
# 函数：从注入集中随机抽取 target_count 个 SNR>8 的事件，返回它们的参数列表
# ------------------------------

def collect_successful_events(total_needed):
    """收集 total_needed 个 SNR>8 的事件，返回它们的完整参数字典列表"""
    successful_events = []
    with tqdm(total=total_needed, desc="Collecting successful events") as pbar:
        while len(successful_events) < total_needed:
            # 随机选择一个超新星族和一个注入事件
            rand_hyper_idx = np.random.randint(0, n_hyper)
            rand_inj_idx = np.random.randint(0, n_inj)
            inj_params_array = inj_data[0, rand_hyper_idx, rand_inj_idx, :]
            injection_params = dict(zip(param_names, inj_params_array))

            mass_1 = injection_params["mass_1"]
            mass_ratio = injection_params["mass_ratio"]
            mass_2 = mass_1 * mass_ratio
            a_1 = injection_params["a_1"]
            a_2 = injection_params["a_2"]
            tilt_1 = np.arccos(injection_params["cos_tilt_1"])
            tilt_2 = np.arccos(injection_params["cos_tilt_2"])
            redshift = injection_params["redshift"]
            luminosity_distance = cosmo.luminosity_distance(redshift).to(u.Mpc).value

            # 随机生成方向、极化等参数
            ra = np.random.uniform(0, 2 * np.pi)
            cos_dec = np.random.uniform(-1, 1)
            dec = np.arccos(cos_dec)
            psi = np.random.uniform(0, np.pi)
            phase = np.random.uniform(0, 2 * np.pi)
            cos_theta_jn = np.random.uniform(-1, 1)
            theta_jn = np.arccos(cos_theta_jn)
            phi_12 = np.random.uniform(0, 2 * np.pi)
            phi_jl = np.random.uniform(0, 2 * np.pi)

            # 计算有效自旋 chi_eff
            cos_tilt_1 = injection_params["cos_tilt_1"]
            cos_tilt_2 = injection_params["cos_tilt_2"]
            chi_eff = (mass_1 * a_1 * cos_tilt_1 + mass_2 * a_2 * cos_tilt_2) / (mass_1 + mass_2)
            chi_p=max(a_1*np.sin(tilt_1),mass_ratio*(4*mass_ratio+3)/(4+3*mass_ratio) *a_2*np.sin(tilt_2))

            bilby_injection_parameters = {
                "mass_1": mass_1, "mass_2": mass_2, "mass_ratio": mass_ratio,
                "a_1": a_1, "a_2": a_2, "tilt_1": tilt_1, "tilt_2": tilt_2,
                "phi_12": phi_12, "phi_jl": phi_jl, "redshift": redshift,
                "luminosity_distance": luminosity_distance, "theta_jn": theta_jn,
                "psi": psi, "phase": phase, "geocent_time": fixed_geocent_time,
                "ra": ra, "dec": dec, "minimum_frequency": 20.0, "reference_frequency": 50.0,
                "chi_eff": chi_eff,"chi_p":chi_p
            }

# 创建包含 Virgo 的探测器列表
            ifos = bilby.gw.detector.InterferometerList(["H1", "L1", "V1"])
            ifos.set_strain_data_from_power_spectral_densities(
                sampling_frequency=sampling_frequency,
                duration=duration,
                start_time=bilby_injection_parameters["geocent_time"] - duration / 2,
            )
            for ifo in ifos:
                ifo.inject_signal(waveform_generator=waveform_generator,
                                parameters=bilby_injection_parameters)

            # 提取每个探测器的 optimal_SNR（bilby 会自动计算）
            snr_H1 = ifos[0].meta_data['optimal_SNR']   # H1
            snr_L1 = ifos[1].meta_data['optimal_SNR']   # L1
            snr_V1 = ifos[2].meta_data['optimal_SNR']   # Virgo

            # 网络 SNR 为三个探测器 SNR 的平方和开根号
            network_snr = np.sqrt(snr_H1**2 + snr_L1**2 + snr_V1**2)

            if network_snr > 8:
                event_data = bilby_injection_parameters.copy()
                event_data["network_snr"] = network_snr
                event_data["total_mass"] = mass_1 + mass_2
                successful_events.append(event_data)
                pbar.update(1)
    return successful_events

# 收集 200,000 个成功事件（可根据需要调整）
total_success_needed = 200000
all_events = collect_successful_events(total_success_needed)

# 将列表转换为字典，其中每个键对应一个 numpy 数组
result_dict = {key: np.array([e[key] for e in all_events]) for key in all_events[0].keys()}

# 保存为 npy 文件
save_path = "successful_events_SNR_gt_8.npy"
np.save(save_path, result_dict)
print(f"已保存 {len(all_events)} 个成功事件的完整参数到 {save_path}")