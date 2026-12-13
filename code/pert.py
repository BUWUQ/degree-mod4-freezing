"""Leading-order theory test.  Claim: M2(theta0+eps, t) = (eps^2/ln2) * S(t) + O(eps^3),
S(t) = sum_{x != 0} |alpha_x|^2,  alpha_x = sum_{k<t, i} <x| C^{-k} X_i C^{k} |0>   (each term is i^e |x>).
C = [RZZ(-pi/2) all bonds] * [RX(theta0) all qubits].  Generators computed by state-vector simulation (no sign bookkeeping)."""
import numpy as np, sys, time
from kicked import m2_complex, G
def layers(Lx, Ly):
    n = Lx * Ly; d = 1 << n; idx = np.arange(d); zz = np.zeros(d)
    for a, b in G.bonds(Lx, Ly): zz += 1.0 - 2.0 * (((idx >> a) & 1) ^ ((idx >> b) & 1))
    return n, d, idx, np.exp(-0.5j * (-np.pi / 2) * zz)
def rx_all(psi, th, n, idx):
    c, s = np.cos(th / 2), -1j * np.sin(th / 2)
    for k in range(n): psi = c * psi + s * psi[idx ^ (1 << k)]
    return psi
def S_of_t(Lx, Ly, theta0, tmax):
    n, d, idx, ph = layers(Lx, Ly)
    C = lambda v: ph * rx_all(v, theta0, n, idx)                 # C = RZZ * RX
    Ci = lambda v: rx_all(np.conj(ph) * v, -theta0, n, idx)       # C^{-1} = RX^{-1} * RZZ^{-1}
    alpha = {}; out = []
    zero = np.zeros(d, complex); zero[0] = 1
    Ck0 = zero.copy()                                              # C^k |0>
    for k in range(tmax):
        for i in range(n):
            v = Ck0[idx ^ (1 << i)]                                # X_i C^k |0>
            for _ in range(k): v = Ci(v)                           # C^{-k}
            j = int(np.argmax(np.abs(v))); amp = v[j]
            assert abs(abs(amp) - 1) < 1e-9, "generator did not map |0> to a basis state"
            if j: alpha[j] = alpha.get(j, 0) + amp
        out.append(sum(abs(a) ** 2 for a in alpha.values()))
        Ck0 = C(Ck0)
    return n, out
if __name__ == "__main__":
    from kicked import evolve
    for (Lx, Ly) in [(3, 4), (4, 4)]:
        for theta0 in [0.0, np.pi / 2]:
            n, S = S_of_t(Lx, Ly, theta0, 6)
            reps, cnt = G.orbit_reps(n, G.lattice_perms(Lx, Ly), flip=False)
            for eps in [0.02, 0.01]:
                st = evolve(Lx, Ly, theta0 + eps, -np.pi / 2, 6)
                meas = [m2_complex(s, n, reps, cnt) / (eps ** 2 / np.log(2)) for s in st]
                print(f"{Lx}x{Ly} theta0={'pi/2' if theta0 else '0'} eps={eps}: S(t)/n tahmin=" + " ".join(f"{v/n:6.2f}" for v in S)
                      + "  |  olculen M2/(n eps^2/ln2)=" + " ".join(f"{v/n:6.2f}" for v in meas), flush=True)
