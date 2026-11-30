# Utilise le toolkit du prof (github.com/PDE-Anonymous/toolkit) cloné dans ./toolkit, et un petit module 'stub' (voir src/stub/).
# Usage : python3 src/generer_toolkit_burgers_N1024.py <debut> [<debut2> ...]  (300 trajectoires par morceau)
import sys, time, numpy as np
sys.path.insert(0,'stub'); sys.path.insert(0,'toolkit')
import fpde_solver as fs
eq = fs.EQUATIONS['burgers'](nu=0.01, c=1.0)
for start in map(int, sys.argv[1:]):
    t0 = time.time()
    fs.make_dataset(eq, 1.0, 2.0, 300, N=1024, L=2*np.pi, T=1.0, Nt=3200, save_every=160, p=2, seed=start,
                    chunk=50, path=f'tk_parts1024/part_{start}.npz', N_out=1024, n_test=0)
    print('morceau', start, 'fini en', round(time.time()-t0), 's', flush=True)
