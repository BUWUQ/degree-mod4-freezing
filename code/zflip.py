"""Hardware-friendly test: add a Z gate (virtual on IBM) on a chosen qubit set each Floquet step.
Z conjugation flips X_i -> -X_i, i.e. effective degree d_eff = d + 2 for those qubits.
Circuit per step: RX(eps) all -> RZZ(-pi/2) all edges -> Z on set S."""
import numpy as np, collections
from magnet import ibm_subgraph
def run_z(n, edges, eps, T, zset):
    d = 1 << n; idx = np.arange(d); zz = np.zeros(d)
    for a, b in edges: zz += 1.0 - 2.0 * (((idx >> a) & 1) ^ ((idx >> b) & 1))
    ph = np.exp(-0.5j * (-np.pi / 2) * zz)
    zmask = sum(1 << q for q in zset); zph = np.where(np.array([bin(int(i) & zmask).count('1') % 2 for i in idx]) == 1, -1.0, 1.0)
    ph = ph * zph
    c, s = np.cos(eps / 2), -1j * np.sin(eps / 2)
    psi = np.zeros(d, complex); psi[0] = 1; out = []
    zs = np.array([1.0 - 2.0 * ((idx >> q) & 1) for q in range(n)])
    for t in range(T):
        for q in range(n): psi = c * psi + s * psi[idx ^ (1 << q)]
        psi = ph * psi; out.append(zs @ (np.abs(psi) ** 2))
    return np.array(out)
if __name__ == "__main__":
    n = 20; E = ibm_subgraph(n); deg = collections.Counter(); [deg.update([a, b]) for a, b in E]
    cls = {dv: [q for q in range(n) if deg[q] == dv] for dv in sorted(set(deg.values()))}
    S2 = cls[2]
    for eps in [0.2, 0.3]:
        for name, zset in [("A: orijinal         ", []), ("B: Z, 2-komsululara ", S2), ("C: Z, tum kubitlere ", list(range(n)))]:
            Z = run_z(n, E, eps, 40, zset)
            pts = [4, 8, 12, 20, 40]
            line = " | ".join(f"d{dv}: " + " ".join(f"{Z[t-1, qs].mean():.2f}" for t in pts) for dv, qs in cls.items())
            print(f"eps={eps} {name} ort<Z> t={pts}: {' '.join(f'{Z[t-1].mean():.3f}' for t in pts)}   [{line}]", flush=True)
