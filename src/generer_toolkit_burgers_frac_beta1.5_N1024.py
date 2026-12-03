# Utilise le toolkit du prof (github.com/PDE-Anonymous/toolkit) cloné dans ./toolkit, et un petit module 'stub' (voir src/stub/).
# Usage : python3 src/generer_toolkit_burgers_frac_beta1.5_N1024.py <debut> [<debut2> ...]  (300 trajectoires par morceau)
# Tâche 3 : Burgers fractionnaire, beta = 1,5, nu = 0,1 (à nu = 0,01 le mur est plus fin qu'un pas de grille : données cassées).
# Fusion : concaténer u des 4 morceaux (0, 300, 600, 900) -> burgers_toolkit_frac_beta1.5_nu0.1_N1024.npz
import sys, time, numpy as np
sys.path.insert(0,'stub'); sys.path.insert(0,'toolkit')
import fpde_solver as fs
eq = fs.EQUATIONS['burgers'](nu=0.1, c=1.0)
for start in map(int, sys.argv[1:]):
    t0 = time.time()
    fs.make_dataset(eq, 1.0, 1.5, 300, N=1024, L=2*np.pi, T=1.0, Nt=3200, save_every=160, p=2, seed=start,
                    chunk=50, path=f'tk_frac1024_nu0.1/part_{start}.npz', N_out=1024, n_test=0)
    print('morceau', start, 'fini en', round(time.time()-t0), 's', flush=True)
