import os
import numpy as np
import matplotlib.pyplot as plt

chip_hizi = 1.023e6
ornek_per_chip = 4
fs = chip_hizi * ornek_per_chip
N = 4096


def gps_uret(N, ornek_per_chip, rng):
    n_chip = N // ornek_per_chip
    kod = rng.choice([-1, 1], size=n_chip)
    return np.repeat(kod, ornek_per_chip)


def gurultu_uret(N, rng):
    gercel = rng.standard_normal(N)
    sanal = rng.standard_normal(N)
    return (gercel + 1j * sanal) / np.sqrt(2)   


def alinan_sinyal(gps, gurultu, snr_db):
    guc_orani = 10 ** (snr_db / 10)
    genlik = np.sqrt(guc_orani)
    return gps * genlik + gurultu

if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    rng = np.random.default_rng(65)
    gps = gps_uret(N, ornek_per_chip, rng)
    gurultu = gurultu_uret(N, rng)

    r_yuksek = alinan_sinyal(gps, gurultu, 10)
    r_dusuk = alinan_sinyal(gps, gurultu, -20)

    fig, ax = plt.subplots(3, 1, figsize=(10, 7), sharex=True)

    ax[0].step(range(200), gps[:200], where="post")
    ax[0].set_title("Temiz GPS sinyali")

    ax[1].plot(r_yuksek.real[:200])
    ax[1].set_title("SNR = +10 dB")

    ax[2].plot(r_dusuk.real[:200])
    ax[2].set_title("SNR = -20 dB")

    ax[2].set_xlabel("örnek numarası")
    fig.tight_layout()
    fig.savefig("results/sinyal_snr.png", dpi=150)
    plt.show()

