"""Phase-tracking Pauli algebra: P = i^e X^x Z^z.  C^{-1} P C with C = RZZ(-pi/2)-layer * RX(theta0)-layer:
inner RZZ^{-1} P RZZ: P -> P (i Z_aZ_b) if anticommuting;  outer RX^{-1} P RX (theta0=pi/2): P -> P (-i X_q) if anticommuting.
S(t) = sum_x |sum i^e|^2 over generators C^{-k} X_i C^k (k<t) with x != 0."""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import sre2d_gpu as G
def mul(P, Q):
    e1, x1, z1 = P; e2, x2, z2 = Q
    return ((e1 + e2 + 2 * (int(np.dot(z1, x2)) % 2)) % 4, x1 ^ x2, z1 ^ z2)
def S_curve(Lx, Ly, theta0, tmax, sign_rx=3):
    n = Lx * Ly; B = G.bonds(Lx, Ly); I = np.eye(n, dtype=int); Z0 = np.zeros(n, int)
    alpha = {}; out = []
    gens = [(0, I[i].copy(), Z0.copy()) for i in range(n)]
    for k in range(tmax):
        for P in gens:
            if P[1].any(): key = tuple(P[1]); alpha[key] = alpha.get(key, 0) + 1j ** P[0]
        out.append(sum(abs(a) ** 2 for a in alpha.values()) / n)
        new = []
        for P in gens:
            for a, b in B:
                zz = I[a] ^ I[b]
                if int(np.dot(P[1], zz)) % 2: P = mul(P, (1, Z0, zz))
            if theta0:
                for q in range(n):
                    if P[2][q]: P = mul(P, (sign_rx, I[q], Z0))
            new.append(P)
        gens = new
    return out
if __name__ == "__main__":
    print("4x4 pi/2:", [round(v, 3) for v in S_curve(4, 4, 1, 6)], " (state-vector: 1,2,5,8,13,18)")
    print("3x4 0   :", [round(v, 3) for v in S_curve(3, 4, 0, 6)], " (state-vector: 1,4,9,16,25,36)")
    print("4x5 pi/2:", [round(v, 3) for v in S_curve(4, 5, 1, 12)], " (state-vector t<=8: 1..8)")
    print("5x5 pi/2:", [round(v, 3) for v in S_curve(5, 5, 1, 12)])
