"""
IBM Quantum deneyi: "donma -> erime" (komsu sayisi mod 4 kurali)

Devre A (IBM 2023 devresi):  her adim  RX(theta) tum kubitler -> RZZ(-pi/2) tum kenarlar
Devre B: ayni + her adim sonunda 2 komsulu kubitlere Z kapisi (IBM'de RZ sanal: hatasiz)
Tahmin: kucuk theta'da A donuk kalir (<Z> ~ 1), B'de 2 komsulu kubitler doner (<Z> belirgin duser, negatife gecer).
A ve B ayni fiziksel kapilarla, ayni gurultuyle calisir; fark yalnizca hatasiz sanal Z kapilari.

KULLANIM
  MOD = "test" : IBM hesabi gerekmez; yerel sahte (fake) backend + Aer gurultu modeliyle calisir.
  MOD = "ibm"  : IBM Quantum hesabinla gercek donanimda calisir (once QiskitRuntimeService kaydi gerekir).
Gereken paketler: pip install qiskit qiskit-ibm-runtime qiskit-aer numpy
"""
import collections, json, time
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp

# ------------------------------------------------------------------ AYARLAR
MOD = "test"                 # "test" veya "ibm"
BACKEND_ADI = None           # "ibm" modunda: ornegin "ibm_torino"; None -> en az mesgul uygun backend
N_KUBIT = 20                 # yamadaki kubit sayisi (20: klasik tahmin kesin hesaplanabilir)
THETA = 0.3                  # RX acisi (radyan); 0.2-0.3 onerilir
ADIMLAR = [0, 2, 4, 6, 8]    # Floquet adim sayilari (derin devre = daha cok gurultu)
SHOTS_PRECISION = 0.02       # Estimator hedef hassasiyeti

# ------------------------------------------------------------------ BACKEND
if MOD == "ibm":
    from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2 as Estimator
    service = QiskitRuntimeService()
    backend = service.backend(BACKEND_ADI) if BACKEND_ADI else service.least_busy(operational=True, simulator=False, min_num_qubits=N_KUBIT)
else:
    from qiskit_ibm_runtime.fake_provider import FakeKyiv
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import EstimatorV2 as Estimator
    backend = AerSimulator.from_backend(FakeKyiv())
print("backend:", backend.name)

# ------------------------------------------------------------------ YAMA SECIMI (heavy-hex'ten baglantili alt graf)
cmap = backend.coupling_map if MOD == "ibm" else FakeKyiv().coupling_map
E_all = sorted({tuple(sorted(e)) for e in cmap.get_edges()})
adj = collections.defaultdict(set)
for a, b in E_all: adj[a].add(b); adj[b].add(a)
start = next(q for q in sorted(adj) if len(adj[q]) == 3)
patch = [start]; frontier = [start]
while len(patch) < N_KUBIT:
    q = frontier.pop(0)
    for r in sorted(adj[q]):
        if r not in patch and len(patch) < N_KUBIT: patch.append(r); frontier.append(r)
idx = {q: i for i, q in enumerate(patch)}
edges = [(idx[a], idx[b]) for a, b in E_all if a in idx and b in idx]
deg = collections.Counter(); [deg.update([a, b]) for a, b in edges]
zset = [q for q in range(N_KUBIT) if deg[q] == 2]                   # etkin derece 2 -> 4 (mod 4 = 0)
print("yama (fiziksel kubitler):", patch)
print("derece dagilimi:", sorted(collections.Counter(deg.values()).items()), "| Z eklenecek 2-komsulu kubitler:", zset)

# ------------------------------------------------------------------ DEVRELER
def devre(t, z_ekle):
    qc = QuantumCircuit(N_KUBIT)
    for _ in range(t):
        for q in range(N_KUBIT): qc.rx(THETA, q)
        for a, b in edges: qc.rzz(-np.pi / 2, a, b)
        if z_ekle:
            for q in zset: qc.rz(np.pi, q)        # Z (global faz farki onemsiz); IBM'de sanal kapi
    return qc

devreler, etiketler = [], []
for t in ADIMLAR:
    for ad, z in [("A", False), ("B", True)]:
        devreler.append(devre(t, z)); etiketler.append((ad, t))
isa = transpile(devreler, backend=backend, initial_layout=patch, optimization_level=1, seed_transpiler=1)
gozlem = [SparsePauliOp.from_sparse_list([("Z", [q], 1.0)], num_qubits=N_KUBIT) for q in range(N_KUBIT)]
pubs = [(c, [o.apply_layout(c.layout) for o in gozlem]) for c in isa]
print("2-kubit kapi sayilari:", {f"{ad}{t}": c.count_ops().get('cz', 0) + c.count_ops().get('ecr', 0) + c.count_ops().get('rzz', 0) for (ad, t), c in zip(etiketler, isa)})

# ------------------------------------------------------------------ CALISTIR
if MOD == "ibm":
    est = Estimator(mode=backend)
else:   # test: FakeKyiv gurultu modeli (gercek donanima benzer hatalar)
    from qiskit_aer.noise import NoiseModel
    est = Estimator(options={"backend_options": {"noise_model": NoiseModel.from_backend(FakeKyiv()), "method": "matrix_product_state"}})
if MOD == "ibm":
    est.options.default_precision = SHOTS_PRECISION
    est.options.resilience_level = 1               # TREX okuma hatasi azaltma
    job = est.run(pubs); print("is kimligi (job id):", job.job_id())
else:
    job = est.run(pubs, precision=SHOTS_PRECISION)
res = job.result()

# ------------------------------------------------------------------ SONUCLAR
sinif = {dv: [q for q in range(N_KUBIT) if deg[q] == dv] for dv in sorted(set(deg.values()))}
cikti = {"backend": backend.name, "patch": patch, "edges": edges, "theta": THETA, "zset": zset, "olcum": {}}
print(f"\ntheta={THETA}: ortalama <Z>  (2 komsulu kubitler | 3 komsulu kubitler)")
for (ad, t), r in zip(etiketler, res):
    z = np.array(r.data.evs, dtype=float)
    cikti["olcum"][f"{ad}{t}"] = z.tolist()
    print(f"  devre {ad}, adim {t:2d}:  {z[sinif.get(2, [])].mean():+.3f}  |  {z[sinif.get(3, [])].mean():+.3f}")
json.dump(cikti, open(f"donma_deneyi_{backend.name}_{int(time.time())}.json", "w"), indent=1)
print("\nNasil okunur:")
print("  - Kuralin imzasi: 2 komsulu kubitlerde B, A'dan belirgin dusuk; 3 komsulu kubitlerde A ile B neredeyse ayni (kontrol grubu).")
print("  - Gurultusuz beklenti (20 kubit, theta=0.3, 2-komsulu): A adim4 ~0.98, adim8 ~0.95 | B adim4 ~0.44, adim8 ~-0.22")
print("  - FakeKyiv gurultu modeliyle (12 kubit, 2-komsulu): A adim4 0.78, adim8 0.57 | B adim4 0.38, adim8 0.00;")
print("    3-komsulu: A 0.67/0.49, B 0.70/0.48 (fark yok = kontrol tutuyor)")
