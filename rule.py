"""Strict track. One cloth-solver iteration without a network: a short L-BFGS whose initial matrix is a small model of the cloth, learned while solving.
Model: Hessian ~ R^-1 (a + b L + c R R) R^-1 / scale,   L = 1 - one-ring mean.
  R        per vertex 3x3, R R = B with B cov(y) B = cov(s): the matrix that maps gradient changes y seen at this vertex (and its ring) onto the
           moves s that caused them. Large along the soft cloth normal, small in the stiff plane. No positions, masses or stiffnesses are read.
  a, b, c  three numbers for the whole cloth (local stiffness, coupling to neighbours, inertia), least squares on the same pairs (s, y).
New time steps are not announced: a pair (s, y) that contradicts the model tenfold cannot come from one step.
Stored per vertex: C, D (6 numbers each), PAIRS + 1 pairs of vectors, g0 and moved = 12 vectors; R is kept too but follows from C and D. L-BFGS-8 stores 16."""
import numpy as np
START  = 1e-3  # m/N       first move ever is -START g; it only has to be small
DECAY  = .98   # -         memory of covariances and fit: about 50 iterations
FLOOR  = 1e-3  # -         smallest relative eigenvalue in the 3x3 roots, smallest a, b, c
SWEEPS = 8     # -         inner conjugate-gradient sweeps on the model; they cost one-ring means, no gradients
MIX    = .2    # -         weight of the newest pair in the overall scale (geometric average)
PAIRS  = 2     # -         recent secant pairs in the L-BFGS part (4 would gain 0.05 points for 4 more stored vectors)
NEW    = 10.   # -         a pair that disagrees with the model by this factor straddles two time steps
GROW   = 1.2   # -         a move may be this much longer than the last move should have been

dot = lambda a, b: float((a*b).sum())
mul = lambda B, v: np.einsum('nij,nj->ni', B, v)

def init(n):
    z = np.zeros((n, 3))
    return dict(C=0., D=0., T=0., h=0., fit=None, scale=1., pairs=[], step=[], g0=z, moved=z, top=0., new=False)

def powers(A, *p):                                                      # symmetric matrix powers, 3x3 per vertex
    w, V = np.linalg.eigh(A); w = np.maximum(w, FLOOR*w.mean(1, keepdims=True) + 1e-300)
    return [(V*(w**q)[:, None]) @ V.transpose(0, 2, 1) for q in p]

def learn(S, s, y, ring):
    w = 1/np.sqrt(dot(s, s)*dot(y, y))
    S['C'] = DECAY*S['C'] + w*y[:, :, None]*y[:, None]; S['D'] = DECAY*S['D'] + w*s[:, :, None]*s[:, None]
    C, D = [A + ring(A.reshape(-1, 9)).reshape(-1, 3, 3) for A in (S['C'], S['D'])]
    H, I = powers(C, .5, -.5); M, = powers(H@D@H, .5); S['R'], Ri = powers(I@M@I, .5, -.5)
    u = mul(Ri, s); *F, t = [ring(v) for v in (u, u - ring(u), mul(S['R'], s), mul(S['R'], y))]   # blurred: the slow errors are smooth
    S['T'] = DECAY*S['T'] + w*np.array([[dot(p, q) for q in F] for p in F])
    S['h'] = DECAY*S['h'] + w*np.array([dot(p, t) for p in F])
    S['fit'] = np.maximum(np.linalg.solve(S['T'] + 1e-9*np.trace(S['T'])*np.eye(3), S['h']), FLOOR)

def model_solve(S, v, ring):                                           # (model Hessian)^-1 v by conjugate gradients
    if S['fit'] is None: return START*v
    (a, b, c), R = S['fit'], S['R']; E = (a + b)*np.eye(3) + c*R@R
    r = p = mul(R, v); x = 0*r; rr = dot(r, r)
    for _ in range(SWEEPS):
        if rr < 1e-300: break
        q = mul(E, p) - b*ring(p); k = rr/dot(p, q); x = x + k*p; r = r - k*q
        rn = dot(r, r); p = r + rn/rr*p; rr = rn
    return S['scale']*mul(R, x)

def update(g, g_prev, s, pinned, nbr_mean, S):
    G = np.sqrt(dot(g, g)); y = g - g_prev; sy = dot(s, y); yHy = dot(y, model_solve(S, y, nbr_mean))
    S['new'] = not S['new'] and (sy <= 0 or yHy > NEW*sy)              # never twice in a row
    if S['new']:                                                       # new time step: its predecessor becomes one pair
        Z, Y = S['moved'] - s, g_prev - S['g0']
        limit = np.sqrt(dot(S['moved'], S['moved']))*G/(S['top'] or 1.) or np.inf; S['top'] = 0.   # at most the whole last step, scaled by |g|
        if dot(Z, Y) > 0: S['step'] = [(Z, Y)]
        S['g0'], S['moved'] = g, 0.
    else:
        ideal = 1.
        if sy > 0:
            if S['fit'] is not None: S['scale'] *= (sy/yHy)**MIX
            learn(S, s, y, nbr_mean); S['pairs'] = (S['pairs'] + [(s, y)])[-PAIRS:]
            ideal = min(max(-dot(s, g_prev)/sy, .1), 2.)               # best length of the last move, relative to its own
        limit = GROW*ideal*np.sqrt(dot(s, s))
    S['top'] = max(S['top'], G)                                        # not |g0|: a false alarm late in a step would make that tiny
    d, P, k = -g, S['step'] + S['pairs'], []
    for a, b in reversed(P): k.append(dot(a, d)/dot(a, b)); d = d - k[-1]*b
    d = model_solve(S, d, nbr_mean)
    for a, b in P: d = d + (k.pop() - dot(b, d)/dot(a, b))*a
    d = d*min(1., limit/np.sqrt(dot(d, d))); S['moved'] = S['moved'] + d
    return d
