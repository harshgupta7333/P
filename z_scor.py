import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler, StandardScaler

data = np.array([10, 15, 20, 25, 30, 35, 40])

def min_max_normalize(data):
    return (data - np.min(data)) / (np.max(data) - np.min(data))


def z_score_normalize(data):
    return (data - np.mean(data)) / np.std(data)

mm_scratch = min_max_normalize(data)
zs_scratch = z_score_normalize(data)


mm_scaler = MinMaxScaler()
mm_sklearn = mm_scaler.fit_transform(data.reshape(-1, 1)).flatten()

zs_scaler = StandardScaler()
zs_sklearn = zs_scaler.fit_transform(data.reshape(-1, 1)).flatten()

fig, axs = plt.subplots(1, 3, figsize=(16, 4))


axs[0].plot(data, marker='o')
axs[0].set_title("Original Data")
axs[0].grid(True)


axs[1].plot(mm_scratch, marker='o', label="Min-Max (Scratch)")
axs[1].plot(zs_scratch, marker='s', label="Z-Score (Scratch)")
axs[1].set_title("Scratch Normalization")
axs[1].legend()
axs[1].grid(True)

axs[2].plot(mm_sklearn, marker='o', label="Min-Max (sklearn)")
axs[2].plot(zs_sklearn, marker='s', label="Z-Score (sklearn)")
axs[2].set_title("Scikit-Learn Normalization")
axs[2].legend()
axs[2].grid(True)

plt.tight_layout()
plt.show()
