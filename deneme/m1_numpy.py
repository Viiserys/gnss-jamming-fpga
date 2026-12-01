import numpy as np
import matplotlib.pyplot as plt

x = np.arange(10)
y = np.zeros((3,4))
t = np.linspace(0,1,5)
print(x.shape, y.shape, x.dtype, t.dtype)

z= x.astype(np.float32)
g = y.reshape(2,6)

a = np.arange(10)
a[0], a[-1]
a[2:5]
a[::2]
a[:200]

m= np.arange(12).reshape(3,4)
m[1,2]
m[:,0]
m[0,:]

tiket = np.array([0,1,1,2,0])

jnr = np.array([-10, 0, 10, 0, -10])
print(tiket[jnr == 0])

t = np.array([1.0, -2.0, 3.0])
print(t*2, t**2, np.abs(t), np.mean(t**2))


i = np.ones((3,4))
satir = np.array([1,2,3,4])
print((i*satir).shape)


rng = np.random.default_rng(42)
gurultu = rng.standard_normal(5)
frekans = rng.uniform(-1.8e6, 1.8e6)
etiket = rng.integers(0,5,size=10)
kod = rng.choice([-1,1], size = 8)

print(gurultu)
print(frekans)
print(etiket)
print(kod)

k = 3 + 4j
print(k.real, k.imag, abs(k), np.angle(k)) # 3.0 4.0 5.0 0.927...
t = np.arange(8) / 8
ton = np.exp(1j * 2 * np.pi * 1 * t) # birim çember üzerinde dönen nokta
print(np.abs(ton)) 


plt.plot(ton.real, ton.imag, "o-")
plt.axis("equal")
plt.show()

