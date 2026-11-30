"""
Générateur de films de PDE 1D (projet MLDM, partie 1).

Domaine : x dans [0, 1), périodique (une barre refermée en anneau), grille de N points.
Chaque film = une condition initiale aléatoire et lisse, puis la solution à n_t instants réguliers.

Règles disponibles (toutes résolues en Fourier) :
  chaleur        u_t = nu * u_xx                       (ordre 2, solution exacte)
  chaleur_frac   u_t = -nu * (-Δ)^(alpha/2) u          (ordre alpha, fractionnaire, solution exacte)
  burgers        u_t + u * u_x = nu * u_xx             (non linéaire, ordre 2)
  allen_cahn     u_t = eps * u_xx + u - u^3            (non linéaire, ordre 2)

Sortie : un fichier .npz avec
  u      : tableau (n_films, n_t, N), float32
  x, t   : la grille d'espace et les instants enregistrés
  infos  : texte décrivant la règle et les réglages

Exemple :
  python generer_donnees.py --regle burgers --nu 0.01 --n_films 1200 --N 256 --T 1.0 --n_t 101 --sortie ../data/raw/burgers_nu0.01.npz
"""
import argparse
import numpy as np


def conditions_initiales(n_films, N, rng, decroissance=2.5, k0=4.0, amplitude=1.0):
    """Courbes aléatoires lisses, périodiques, de moyenne nulle.
    Chaque vague de fréquence k reçoit un poids qui diminue avec k : les vagues rapides sont petites."""
    k = np.fft.rfftfreq(N, d=1.0 / N)
    poids = (1.0 + (k / k0) ** 2) ** (-decroissance / 2.0)
    poids[0] = 0.0
    coeffs = (rng.standard_normal((n_films, k.size)) + 1j * rng.standard_normal((n_films, k.size))) * poids
    u0 = np.fft.irfft(coeffs, n=N, axis=-1)
    u0 = u0 / u0.std(axis=-1, keepdims=True) * amplitude
    return u0


def nombres_d_onde(N):
    """Les fréquences angulaires 2πk de la FFT réelle, sur un domaine de longueur 1."""
    return 2.0 * np.pi * np.fft.rfftfreq(N, d=1.0 / N)


def lineaire_exact(u0, symbole, temps):
    """Pour une règle linéaire u_t = L u : chaque vague est multipliée par exp(symbole * t)."""
    u0_hat = np.fft.rfft(u0, axis=-1)
    films = np.empty((u0.shape[0], len(temps), u0.shape[1]))
    for j, t in enumerate(temps):
        films[:, j] = np.fft.irfft(u0_hat * np.exp(symbole * t), n=u0.shape[1], axis=-1)
    return films


def ifrk4(u0, symbole, non_lineaire, temps, dt):
    """Schéma « facteur intégrant + Runge-Kutta 4 » : la partie linéaire (raide) est traitée exactement,
    la partie non linéaire par RK4. Anti-repliement par la règle des 2/3."""
    N = u0.shape[1]
    k_max = N // 3
    filtre = np.ones(N // 2 + 1)
    filtre[k_max:] = 0.0

    def N_hat(v_hat):
        return non_lineaire(v_hat) * filtre

    E = np.exp(symbole * dt / 2.0)
    E2 = E * E
    v = np.fft.rfft(u0, axis=-1)
    films = np.empty((u0.shape[0], len(temps), N))
    films[:, 0] = u0
    t = 0.0
    for j in range(1, len(temps)):
        n_pas = int(round((temps[j] - t) / dt))
        for _ in range(n_pas):
            a = N_hat(v)
            b = N_hat(E * (v + dt / 2 * a))
            c = N_hat(E * v + dt / 2 * b)
            d = N_hat(E2 * v + dt * E * c)
            v = E2 * v + dt / 6 * (E2 * a + 2 * E * (b + c) + d)
        t = temps[j]
        films[:, j] = np.fft.irfft(v, n=N, axis=-1)
        if not np.all(np.isfinite(films[:, j])):
            raise RuntimeError(f"La simulation a explosé vers t = {t:.3f} : réduire dt.")
    return films


def generer(regle, n_films, N, T, n_t, nu, alpha, eps, dt, graine):
    rng = np.random.default_rng(graine)
    x = np.arange(N) / N
    temps = np.linspace(0.0, T, n_t)
    u0 = conditions_initiales(n_films, N, rng)
    kk = nombres_d_onde(N)
    ik = 1j * kk

    if regle == "chaleur":
        films = lineaire_exact(u0, -nu * kk ** 2, temps)
        infos = f"chaleur u_t = {nu} u_xx"
    elif regle == "chaleur_frac":
        films = lineaire_exact(u0, -nu * np.abs(kk) ** alpha, temps)
        infos = f"chaleur fractionnaire u_t = -{nu} (-Δ)^({alpha}/2) u"
    elif regle == "burgers":
        def nl(v_hat):
            u = np.fft.irfft(v_hat, n=N, axis=-1)
            return -0.5 * ik * np.fft.rfft(u * u, axis=-1)        # -(u^2/2)_x = -u u_x
        films = ifrk4(u0, -nu * kk ** 2, nl, temps, dt)
        infos = f"burgers u_t + u u_x = {nu} u_xx"
    elif regle == "allen_cahn":
        def nl(v_hat):
            u = np.fft.irfft(v_hat, n=N, axis=-1)
            return np.fft.rfft(u - u ** 3, axis=-1)
        u0 = 0.5 * u0                                              # départ modéré, entre -1 et 1
        films = ifrk4(u0, -eps * kk ** 2, nl, temps, dt)
        infos = f"allen-cahn u_t = {eps} u_xx + u - u^3"
    else:
        raise ValueError(f"Règle inconnue : {regle}")

    infos += f" | N={N}, T={T}, n_t={n_t}, n_films={n_films}, graine={graine}"
    return films.astype(np.float32), x, temps, infos


def main():
    p = argparse.ArgumentParser(description="Génère des films de PDE 1D périodiques.")
    p.add_argument("--regle", required=True, choices=["chaleur", "chaleur_frac", "burgers", "allen_cahn"])
    p.add_argument("--n_films", type=int, default=1200)
    p.add_argument("--N", type=int, default=256)
    p.add_argument("--T", type=float, default=1.0)
    p.add_argument("--n_t", type=int, default=101)
    p.add_argument("--nu", type=float, default=0.01)
    p.add_argument("--alpha", type=float, default=1.5)
    p.add_argument("--eps", type=float, default=0.001)
    p.add_argument("--dt", type=float, default=1e-3)
    p.add_argument("--graine", type=int, default=0)
    p.add_argument("--sortie", required=True)
    a = p.parse_args()

    films, x, temps, infos = generer(a.regle, a.n_films, a.N, a.T, a.n_t, a.nu, a.alpha, a.eps, a.dt, a.graine)
    np.savez_compressed(a.sortie, u=films, x=x, t=temps, infos=infos)
    print(infos)
    print(f"Enregistré : {a.sortie}  forme {films.shape}  min {films.min():.3f}  max {films.max():.3f}")


if __name__ == "__main__":
    main()
