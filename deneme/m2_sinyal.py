import numpy as np
from scipy.signal import firwin, lfilter
from scipy.signal import stft

fs, N = 1000.0, 1000
n = np.arange(N)
f_anlik = 50 + 100 * (n/N)
faz = 2 * np.pi * np.cumsum(f_anlik) / fs
x = np.exp(1j * faz)

periyot, doluluk = 200, 0.3 # örnek cinsinden
kapi = ((n % periyot) < doluluk * periyot) # True/False dizisi
x_darbeli = x * kapi


rng = np.random.default_rng(1)
x = rng.standard_normal(4096) + 1j * rng.standard_normal(4096)
f, t, Z = stft(x, fs=4.092e6, nperseg=64, noverlap=0,
return_onesided=False, boundary=None, padded=False)
print(Z.shape) # (64, 64): (frekans, zaman)
print(f[:3], f[31:34]) # 0'dan başlar, ortada negatife atlar
Z = np.fft.fftshift(Z, axes=0) # negatif frekansları alta al
f = np.fft.fftshift(f)


d = 20 * np.log10(np.abs(Z) + 1e-12) # büyüklük → dB (genlik için 20·log10)
dmin, dmax = -60.0, 0.0 # sabit aralık (veriden belirle)
g = np.clip((d - dmin) / (dmax - dmin), 0, 1)
img = np.round(g * 255).astype(np.uint8)

print(img)