import numpy as np
import matplotlib.pyplot as plt

chip_hizi = 1.023e6
ornek_per_chip = 4
fs = chip_hizi * ornek_per_chip
N = 4096
sure = N/fs
n_chip = int(round(chip_hizi * sure)) #1024

rng = np.random.default_rng(65)

kod = rng.choice([-1, 1], size = n_chip)

gps = np.repeat(kod, ornek_per_chip)

sanal = rng.standard_normal(N)
gercel = rng.standard_normal(N)
gurultu = ((gercel + 1j * sanal) / np.sqrt(2))

def alinan_sinyal(gps, gurultu, snr_db):
    guc_orani = 10 ** (snr_db / 10)
    genlik = np.sqrt(guc_orani)
    olceklenmis_gps = gps * genlik
    r = olceklenmis_gps + gurultu
    return r

r_yuksek = alinan_sinyal(gps, gurultu, 10)      # SNR = +10 dB
r_dusuk  = alinan_sinyal(gps, gurultu, -20)      # SNR = -20 dB

fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)

ax[0].step(range(200), gps[:200], where="post")
ax[0].set_title("Temiz GPS sinyali")

ax[1].plot(r_yuksek.real[:200])                    # r_yuksek'in ilk 200 örneğinin GERÇEL kısmı
ax[1].set_title("SNR = +10 dB")

ax[2].plot(r_dusuk.real[:200])                    # r_dusuk için aynısı
ax[2].set_title("SNR = -20 dB")

ax[2].set_xlabel("örnek numarası")
fig.tight_layout()
fig.savefig("results/sinyal_snr.png", dpi=150)
plt.show()
