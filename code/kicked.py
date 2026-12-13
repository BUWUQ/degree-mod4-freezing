"""Exact M2 of kicked-Ising (IBM 'utility'-type) states on Lx x Ly tori, complex amplitudes.
U = prod_<ij> RZZ(phi) * prod_i RX(theta);  RX(t)=exp(-i t X/2), RZZ(p)=exp(-i p ZZ/2).  Start |0...0>.
Symmetry used: lattice permutations (translations x point group). No spin-flip symmetry (initial state breaks it)."""
import sys, os, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sre2d_gpu as G

def evolve(Lx, Ly, theta, phi, steps):
    n = Lx * Ly; d = 1 << n; idx = np.arange(d)
    zz = np.zeros(d)
    for a, b in G.bonds(Lx, Ly):
        zz += 1.0 - 2.0 * (((idx >> a) & 1) ^ ((idx >> b) & 1))
    phase = np.exp(-0.5j * phi * zz)
    c, s = np.cos(theta / 2), -1j * np.sin(theta / 2)
    psi = np.zeros(d, complex); psi[0] = 1.0
    out = []
    for t in range(steps):
        for k in range(n):                      # RX on every qubit
            p2 = psi[idx ^ (1 << k)]
            psi = c * psi + s * p2
        psi = phase * psi                       # RZZ on every bond
        out.append(psi.copy())
    return out

def m2_complex(psi, n, reps, counts):
    idx = np.arange(psi.size); tot = 0.0
    for x, cnt in zip(reps, counts):
        f = np.conj(psi[idx ^ int(x)]) * psi
        G.fwht_inplace(f, n)
        a = np.abs(f) ** 2
        tot += float(cnt) * float(np.sum(a * a))
    return -np.log2(tot / psi.size)

def m2_bruteforce(psi, n):   # explicit Pauli strings, independent check (small n)
    P = [np.eye(2), np.array([[0, 1], [1, 0]]), np.array([[0, -1j], [1j, 0]]), np.diag([1, -1])]
    tot = 0.0
    import itertools
    for ps in itertools.product(range(4), repeat=n):
        M = np.array([[1.0]])
        for p in reversed(ps): M = np.kron(M, P[p])   # qubit 0 = least significant bit
        tot += abs(np.vdot(psi, M @ psi)) ** 4
    return -np.log2(tot / 2 ** n)

if __name__ == "__main__":
    # validation 1: 2x3 torus-like (n=6) vs explicit Pauli strings
    for (Lx, Ly) in [(2, 3)]:
        n = Lx * Ly; reps, cnt = G.orbit_reps(n, G.lattice_perms(Lx, Ly), flip=False)
        allr = np.arange(1 << n); ones = np.ones(1 << n)
        for th in [0.3, 1.1]:
            psi = evolve(Lx, Ly, th, -np.pi / 2, 3)[-1]
            a, b, c = m2_complex(psi, n, reps, cnt), m2_complex(psi, n, allr, ones), m2_bruteforce(psi, n)
            print(f"{Lx}x{Ly} th={th}: symmetric={a:.10f} full={b:.10f} explicit={c:.10f}")
    # validation 2: 3x3 and 4x4 symmetric vs full XOR-FWHT
    for (Lx, Ly) in [(3, 3), (4, 4)]:
        n = Lx * Ly; P = G.lattice_perms(Lx, Ly); reps, cnt = G.orbit_reps(n, P, flip=False)
        psi = evolve(Lx, Ly, 0.7, -np.pi / 2, 4)[-1]
        t = time.time(); a = m2_complex(psi, n, reps, cnt); ta = time.time() - t
        t = time.time(); b = m2_complex(psi, n, np.arange(1 << n), np.ones(1 << n)); tb = time.time() - t
        err = max(float(np.abs(psi[np.array([sum(((i >> q) & 1) << p[q] for q in range(n)) for i in range(1 << n)])] - psi).max()) for p in P[:5])
        print(f"{Lx}x{Ly}: reps {len(reps)}/{1<<n}, symmetric={a:.10f} ({ta:.1f}s) full={b:.10f} ({tb:.1f}s) diff={abs(a-b):.1e} sym.err={err:.1e}")
