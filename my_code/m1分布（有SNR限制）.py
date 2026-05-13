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

all_masses = np.load('m1_distribution_data/successful_masses_SNR>8.npy')

plt.figure(figsize=(10, 6))
plt.hist(all_masses,density=True,bins=100, edgecolor='black', alpha=0.7)
plt.ylabel("无SNR限制时m1分布", fontsize=12)
plt.yscale("log")
plt.grid(True, linestyle='--', alpha=0.5)
plt.tight_layout()
plt.xlabel("m1", fontsize=12)
plt.savefig("m1_distribution_data/SNR>8时m1分布")
plt.show()