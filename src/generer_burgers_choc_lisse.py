# Burgers ν = 0,001 avec des conditions initiales LISSES, du même type que Li et al. (2020) :
# champ gaussien de covariance 625(−Δ + 25 I)^(−2) → amplitude de la vague k ∝ 25 / (4π²k² + 25)
import sys, time, numpy as np
sys.path.insert(0, 'src'); from generer_donnees import nombres_d_onde, ifrk4
N, n_films, nu, dt = 2048, 1200, 0.001, 1e-4
rng = np.random.default_rng(0)
k = np.fft.rfftfreq(N, d=1.0 / N)
poids = 25.0 / (4 * np.pi**2 * k**2 + 25.0); poids[0] = 0.0
coeffs = (rng.standard_normal((n_films, k.size)) + 1j * rng.standard_normal((n_films, k.size))) * poids
u0 = np.fft.irfft(coeffs, n=N, axis=-1)
u0 = u0 / u0.std() * 0.6                      # même échelle pour toutes les courbes (écart-type global 0,6)
kk = nombres_d_onde(N); ik = 1j * kk
def nl(v):
    u = np.fft.irfft(v, n=N, axis=-1); return -0.5 * ik * np.fft.rfft(u * u, axis=-1)
temps = np.linspace(0, 1, 11); t0 = time.time()
films = ifrk4(u0, -nu * kk**2, nl, temps, dt)
films = films[:, :, ::2].astype(np.float32); x = (np.arange(N) / N)[::2]
infos = ("burgers u_t + u u_x = 0.001 u_xx | CI lisses type Li et al. (amplitude 25/(4π²k²+25), écart-type 0,6) | "
         "N=2048 simulé (dt=1e-4), gardé 1024 | T=1, n_t=11, n_films=1200, graine=0")
np.savez_compressed('/mnt/user-data/outputs/burgers_choc_lisse_nu0.001.npz', u=films, x=x, t=temps, infos=infos)
pente = np.abs(np.diff(films[:, -1], axis=-1)).max(axis=-1) * 1024
print(infos); print('forme', films.shape, 'pente max finale médiane', np.median(pente).round(0), 'temps', round(time.time() - t0), 's')
