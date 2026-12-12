import numpy as np
from sinyal import gps_uret, gurultu_uret, alinan_sinyal, N, fs
from scipy.signal import firwin, lfilter

def cw(N, fs, rng):
    f = rng.uniform(-1.8e6, 1.8e6)
    faz = rng.uniform(0, 2 * np.pi)
    n = np.arange(N)
    return np.exp(1j * (2 * np.pi * f * n / fs + faz))

def chirp(N, fs, rng):
    f_bas = rng.uniform(-1.8e6, 1.8e6)
    f_bitis = rng.uniform(-1.8e6, 1.8e6)
    while abs(f_bitis - f_bas) < 0.5e6:
        f_bitis = rng.uniform(-1.8e6, 1.8e6)
    periyot = int(rng.uniform(50e-6, 500e-6) * fs)
    n = np.arange(N)
    testere_orani = (n % periyot ) / periyot
    f_anlik = f_bas + (f_bitis - f_bas)*testere_orani
    faz = 2*np.pi*np.cumsum(f_anlik) / fs
    return np.exp(1j * faz)

def darbe(N, fs, rng):
    ton = cw(N, fs, rng)
    periyot = int(rng.uniform(100e-6, 500e-6) * fs)
    doluluk_orani = rng.uniform(0.1, 0.5)
    kayma = rng.integers(0, periyot)
    n = np.arange(N)
    kapi = ((n + kayma) % periyot) < doluluk_orani * periyot
    return ton * kapi

def dar_bant(N, fs, rng):
    fc = rng.uniform(-1.5e6, 1.5e6)
    B =  rng.uniform(100e3, 500e3)  
    h =  firwin(numtaps=129, cutoff=B/2, fs=fs)
    n =  np.arange(N)
    beyaz = rng.standard_normal(N+129) + 1j * rng.standard_normal(N+129)
    dar = lfilter(h, 1.0, beyaz)[129:] 
    kaydirma = dar * np.exp(1j*2*np.pi*fc*n/fs)
    return kaydirma / np.sqrt(np.mean(np.abs(kaydirma)**2))
    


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
    j = darbe(N, fs, rng)


    fig, ax = plt.subplots(1, 3, figsize=(12, 4))
    for i, jnr in enumerate([0, -10, -20]):
        r = alinan_sinyal(gps, gurultu, -20) + jnr_ayarla(j, jnr)

        f, t, Z = stft(r, fs=fs, nperseg=64, noverlap=0,
                       return_onesided=False, boundary=None, padded=False)
        Z = np.fft.fftshift(Z, axes=0)
        f = np.fft.fftshift(f)
        d = 20 * np.log10(np.abs(Z) + 1e-12)

        ax[i].imshow(d, aspect="auto", origin="lower", vmin=-40, vmax=0,
                     extent=[t[0]*1e3, t[-1]*1e3, f[0]/1e6, f[-1]/1e6])
        ax[i].set_title(f"JNR = {jnr} dB")
        ax[i].set_xlabel("zaman (ms)")

    x = dar_bant(N, fs, rng)      # return edilen normalize sinyal x'e gelir
    y = dar_bant(N, fs, rng)      # ikinci çağrı: farklı fc, B ve gürültü

    print(len(x))                          # 4096
    print(np.mean(np.abs(x)**2))           # ~1.0
    print(x[0], y[0])                      # farklı olmalı

    ax[0].set_ylabel("frekans (MHz)")
    fig.tight_layout()
    fig.savefig("results/darbe_jnr.png", dpi=150)
    plt.show()
    