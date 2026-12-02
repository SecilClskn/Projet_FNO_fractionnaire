# Régénère un jeu « type Li et al. (2020) » pour Burgers ν = 0,001 (comme burgers_v1000_t200_r1024_N2048.mat,
# devenu introuvable) : u0 ~ N(0, 625(−Δ + 25 I)^(−2)) périodique sur [0, 1] (GRF1 de Li et al. : sigma = 25,
# tau = 5, gamma = 2), u_t + u u_x = ν u_xx, T = 1. Résolu à N = 2048 (dt = 1e-4), gardé 1024 points.
# Usage : python3 gen_li1000.py <debut> <nombre>  → li/part_<debut>.npz (a, u)
import sys, time, numpy as np
sys.path.insert(0, '/home/claude/Projet_FNO_fractionnaire/src'); from generer_donnees import nombres_d_onde, ifrk4
debut, nombre = int(sys.argv[1]), int(sys.argv[2])
N, nu, dt = 2048, 0.001, 1e-4
rng = np.random.default_rng(1000 + debut)
x = np.arange(N) / N
K = N // 2 - 1
k = np.arange(1, K + 1)
eig = np.sqrt(2) * 25.0 * ((2 * np.pi * k) ** 2 + 25.0) ** (-1.0)
al = rng.standard_normal((nombre, K)) * eig; be = rng.standard_normal((nombre, K)) * eig
c = np.zeros((nombre, N // 2 + 1), complex)
c[:, 1:K + 1] = (al - 1j * be) * N / 2          # Σ al cos(2πkx) + be sin(2πkx)
u0 = np.fft.irfft(c, n=N, axis=-1)
kk = nombres_d_onde(N); ik = 1j * kk
def nl(v):
    u = np.fft.irfft(v, n=N, axis=-1); return -0.5 * ik * np.fft.rfft(u * u, axis=-1)
t0 = time.time()
films = ifrk4(u0, -nu * kk**2, nl, np.array([0.0, 1.0]), dt)
a, u = films[:, 0, ::2].astype(np.float32), films[:, -1, ::2].astype(np.float32)
np.savez(f'li/part_{debut}.npz', a=a, u=u)
print('morceau', debut, 'fini en', round(time.time() - t0), 's | std a', a.std().round(3), '| fini', np.isfinite(u).all(), flush=True)
