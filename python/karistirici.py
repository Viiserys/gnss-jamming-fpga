import numpy as np
from sinyal import gps_uret, gurultu_uret, alinan_sinyal, N, fs


def cw(N, fs, rng):
    f = rng.uniform(-1.8e6, 1.8e6)
    faz = rng.uniform(0, 2 * np.pi)
    n = np.arange(N)
    return np.exp(1j * (2 * np.pi * f * n / fs + faz))


def jnr_ayarla(j, jnr_db):
    P = np.mean(np.abs(j)**2)
    guc_orani = 10 ** (jnr_db / 10)
    return j * np.sqrt(guc_orani / P)


if __name__ == "__main__":
    from scipy.signal import stft
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(0)
    gps = gps_uret(N, 4, rng)
    gurultu = gurultu_uret(N, rng)
    r = alinan_sinyal(gps, gurultu, -20) + jnr_ayarla(cw(N, fs, rng), 0)

    f, t, Z = stft(r, fs=fs, nperseg=64, noverlap=0,
                   return_onesided=False, boundary=None, padded=False)
    Z = np.fft.fftshift(Z, axes=0)
    f = np.fft.fftshift(f)
    d = 20 * np.log10(np.abs(Z) + 1e-12)
    print(d.shape)          # (64, 64) olmalı

    plt.imshow(d, aspect="auto", origin="lower",
               extent=[t[0]*1e3, t[-1]*1e3, f[0]/1e6, f[-1]/1e6])
    plt.xlabel("zaman (ms)"); plt.ylabel("frekans (MHz)")
    plt.colorbar(label="dB")
    plt.show()