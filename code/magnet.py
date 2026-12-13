"""Leading-order magnetization near the zero-field Clifford point:  <Z_i>(t) ~ 1 - (eps^2/2) |a_{d_i}(t)|^2,
a_d(t) = sum_{k<t} w_d(k),  w_d(k) = (-1)^{d*floor(k/2)} * (i^d if k odd else 1).
Exact state-vector check on graphs (IBM Eagle subgraph, 3x4 torus)."""
import numpy as np, collections, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import sre2d_gpu as G
def a2(d, t):
    s = sum(((-1) ** (d * (k // 2))) * ((1j ** d) if k % 2 else 1) for k in range(t)); return abs(s) ** 2
def run(n, edges, eps, T):
    d = 1 << n; idx = np.arange(d); zz = np.zeros(d)
    for a, b in edges: zz += 1.0 - 2.0 * (((idx >> a) & 1) ^ ((idx >> b) & 1))
    ph = np.exp(-0.5j * (-np.pi / 2) * zz); c, s = np.cos(eps / 2), -1j * np.sin(eps / 2)
    psi = np.zeros(d, complex); psi[0] = 1; out = []
    zsign = [1.0 - 2.0 * ((idx >> q) & 1) for q in range(n)]
    for t in range(1, T + 1):
        for q in range(n): psi = c * psi + s * psi[idx ^ (1 << q)]
        psi = ph * psi; p = np.abs(psi) ** 2
        out.append([float(np.dot(p, zsign[q])) for q in range(n)])
    return np.array(out)
def ibm_subgraph(m):
    from qiskit_ibm_runtime.fake_provider import FakeKyiv
    E = sorted({tuple(sorted(e)) for e in FakeKyiv().coupling_map.get_edges()})
    adj = collections.defaultdict(set)
    for a, b in E: adj[a].add(b); adj[b].add(a)
    start = next(q for q in sorted(adj) if len(adj[q]) == 3); sub = [start]; fr = [start]
    while len(sub) < m:
        q = fr.pop(0)
        for r in sorted(adj[q]):
            if r not in sub and len(sub) < m: sub.append(r); fr.append(r)
    mp = {q: i for i, q in enumerate(sub)}; return [(mp[a], mp[b]) for a, b in E if a in mp and b in mp]
if __name__ == "__main__":
    cases = {"IBM Eagle alt graf (20 kubit)": (20, ibm_subgraph(20)), "torus 3x4 (hep 4 komsu)": (12, G.bonds(3, 4))}
    for name, (n, edges) in cases.items():
        deg = collections.Counter(); [deg.update([a, b]) for a, b in edges]
        for eps in [0.1, 0.05]:
            Zt = run(n, edges, eps, 12)
            print(f"\n{name}, eps={eps}  (derece dagilimi {sorted(collections.Counter(deg.values()).items())})")
            for dv in sorted(set(deg.values())):
                qs = [q for q in range(n) if deg[q] == dv]
                meas = [(1 - Zt[t - 1, qs].mean()) / (eps ** 2 / 2) for t in range(1, 13)]
                pred = [a2(dv, t) for t in range(1, 13)]
                print(f"  derece {dv}: tahmin (1-<Z>)/(eps^2/2) = {np.round(pred,2).tolist()}")
                print(f"            olculen                     = {np.round(meas,2).tolist()}")
