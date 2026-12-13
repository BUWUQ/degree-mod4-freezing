import numpy as np, collections, itertools, time
from fisher_graph import S_curve
import os, sys; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import sre2d_gpu as G
def evolve_graph(n, edges, th, steps):
    d = 1 << n; idx = np.arange(d); zz = np.zeros(d)
    for a, b in edges: zz += 1.0 - 2.0 * (((idx >> a) & 1) ^ ((idx >> b) & 1))
    ph = np.exp(-0.5j * (-np.pi / 2) * zz); c, s = np.cos(th / 2), -1j * np.sin(th / 2)
    psi = np.zeros(d, complex); psi[0] = 1; out = []
    for _ in range(steps):
        for k in range(n): psi = c * psi + s * psi[idx ^ (1 << k)]
        psi = ph * psi; out.append(psi.copy())
    return out
def m2_full(psi, n):
    idx = np.arange(1 << n); tot = 0.0
    for x in range(1 << n):
        f = np.conj(psi[idx ^ x]) * psi; G.fwht_inplace(f, n); a = np.abs(f) ** 2; tot += float(np.sum(a * a))
    return -np.log2(tot / (1 << n))
# graphs: 12-ring (all degree 2); 12-qubit induced connected subgraph of IBM Eagle containing degree-3 nodes
from qiskit_ibm_runtime.fake_provider import FakeKyiv
E = sorted({tuple(sorted(e)) for e in FakeKyiv().coupling_map.get_edges()})
adj = collections.defaultdict(set)
for a, b in E: adj[a].add(b); adj[b].add(a)
start = next(q for q in adj if len(adj[q]) == 3); sub = [start]; frontier = [start]
while len(sub) < 12:
    q = frontier.pop(0)
    for r in sorted(adj[q]):
        if r not in sub and len(sub) < 12: sub.append(r); frontier.append(r)
m = {q: i for i, q in enumerate(sub)}; subE = [(m[a], m[b]) for a, b in E if a in m and b in m]
deg = collections.Counter(); [deg.update([a, b]) for a, b in subE]
graphs = {"halka-12 (hep 2 komsu)": (12, [(i, (i + 1) % 12) for i in range(12)]),
          f"IBM alt graf-12 (derece {sorted(collections.Counter(deg.values()).items())})": (12, subE)}
for name, (n, edges) in graphs.items():
    pred = S_curve(n, edges, 0, 8)
    for eps in [0.05, 0.02]:
        st = evolve_graph(n, edges, eps, 8)
        meas = [m2_full(s, n) / (n * eps ** 2 / np.log(2)) for s in st]
        print(f"{name}, theta=eps={eps}: tahmin S/n={np.round(pred,3).tolist()}\n      olculen     ={np.round(meas,3).tolist()}", flush=True)
