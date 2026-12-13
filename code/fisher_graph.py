"""Leading-order magic for U = [RZZ(-pi/2) on all edges * RX(theta0+eps) on all qubits]^t from |0..0>, any graph.
M2 ~ (eps^2/ln2) * S(t),  S(t) = F_Q of K = 1/2 sum_{k<t,i} C^{-k} X_i C^{k}  ( = sum_{x!=0} |alpha_x|^2 ).
Vectorized phase-tracking Pauli algebra: rows = generators, P = i^e X^x Z^z."""
import numpy as np
def S_curve(n, edges, theta0_is_half_pi, tmax):
    E = np.array(edges)
    x = np.eye(n, dtype=np.uint8); z = np.zeros((n, n), np.uint8); e = np.zeros(n, np.int64)
    alpha = {}; out = []
    for k in range(tmax):
        for r in range(n):
            if x[r].any():
                key = x[r].tobytes(); alpha[key] = alpha.get(key, 0) + 1j ** int(e[r] % 4)
        out.append(sum(abs(a) ** 2 for a in alpha.values()))
        # inner: RZZ^{-1} P RZZ : P -> P (i Z_a Z_b) if anticommuting (x_a + x_b odd); phase +1 (x-part of ZZ is 0)
        for a, b in E:
            ac = (x[:, a] ^ x[:, b]).astype(bool)
            z[ac, a] ^= 1; z[ac, b] ^= 1; e[ac] += 1
        if theta0_is_half_pi:
            # outer: RX(pi/2)^{-1} P RX(pi/2) : P -> P (-i X_q) for each q with z_q = 1; (X^xZ^z)X_q = (-1)^{z_q} X^{x+e_q} Z^z
            cnt = z.sum(1).astype(np.int64); e += 3 * cnt + 2 * cnt; x ^= z
    return np.array(out) / n
if __name__ == "__main__":
    import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import sre2d_gpu as G
    for (Lx, Ly, half, ref) in [(4, 4, 1, [1, 2, 5, 8, 13, 18]), (3, 4, 0, [1, 4, 9, 16, 25, 36]), (3, 4, 1, [1, 2, 3, 4, 5, 6, 9, 8]), (5, 5, 1, [1, 2, 3, 4, 5, 8, 11, 12])]:
        s = S_curve(Lx * Ly, G.bonds(Lx, Ly), half, len(ref))
        print(f"dogrulama {Lx}x{Ly} {'pi/2' if half else '0'}: {np.round(s,3).tolist()}  beklenen {ref}  {'OK' if np.allclose(s, ref) else 'HATA'}")
