"""A hanging square of springs, solved with rule.py. Needs numpy. Run: python3 example.py"""
import numpy as np
import rule

N, SIDE, MASS, K, DT = 24, .4, .03, 60., 1/300                          # points per side, m, kg, N/m, s
grid = np.stack(np.meshgrid(np.arange(N), np.arange(N), indexing='ij'), -1).reshape(-1, 2)
rest = np.c_[grid*SIDE/(N - 1), np.zeros(N*N)]
idx = np.arange(N*N).reshape(N, N)
E = np.concatenate([np.c_[a.ravel(), b.ravel()] for a, b in (           # springs: along both threads and both diagonals
    (idx[1:], idx[:-1]), (idx[:, 1:], idx[:, :-1]), (idx[1:, 1:], idx[:-1, :-1]), (idx[1:, :-1], idx[:-1, 1:]))])
length = np.linalg.norm(rest[E[:, 0]] - rest[E[:, 1]], axis=1)
m, pinned = MASS/N**2, np.zeros(N*N, bool); pinned[[0, N - 1]] = True   # two corners are held

count = np.bincount(np.r_[E.ravel(), np.arange(N*N)], minlength=N*N)
def ring(v):                                                            # mean over a point and its neighbours, array (points, k)
    s = v.copy(); np.add.at(s, E[:, 0], v[E[:, 1]]); np.add.at(s, E[:, 1], v[E[:, 0]]); return s/count[:, None]

def gradient(x, target):                                                # of the implicit Euler energy: inertia + springs
    d = x[E[:, 0]] - x[E[:, 1]]; l = np.linalg.norm(d, axis=1); f = (K*(l - length)/l)[:, None]*d
    g = m/DT**2*(x - target); np.add.at(g, E[:, 0], f); np.add.at(g, E[:, 1], -f); g[pinned] = 0
    return g

x, v = rest.copy(), np.zeros((N*N, 3))
state, g_prev, dx = rule.init(N*N), np.zeros_like(x), np.zeros_like(x)  # kept from one time step to the next
for step in range(150):
    start, target = x.copy(), x + DT*v + DT**2*np.array([0, 0, -9.81]); target[pinned] = x[pinned]
    first = np.linalg.norm(gradient(target, target)); x = target.copy()
    for iteration in range(10):
        g = gradient(x, target)
        dx = np.where(pinned[:, None], 0, rule.update(g, g_prev, dx, pinned, ring, state)); x = x + dx; g_prev = g
    v = (x - start)/DT
    if step % 30 == 29: print(f'{(step + 1)*DT:.2f} s   lowest point {x[:, 2].min():+.3f} m   residual left {np.linalg.norm(gradient(x, target))/first:.1e}')
