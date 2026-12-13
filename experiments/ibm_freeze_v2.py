"""
IBM Quantum deneyi v2: "donma -> erime" (komsu sayisi mod 4 kurali) — genisletilmis
Devreler (her adim: RX(theta) tum kubitler -> RZZ(-pi/2) tum kenarlar -> [sanal Z]):
  A: orijinal IBM devresi                    -> beklenti: donuk
  B: + Z (sanal) 2 komsulu kubitlere          -> beklenti: 2 komsulular erir (etkin derece 4)
  D: + Z (sanal) 3 komsulu kubitlere          -> beklenti: hicbir sey erimez (etkin derece 5, yine tek) = KONTROL
Iki ayri 20 kubitlik yama, iki aci, hata cubuklari (Estimator stds).

KULLANIM: once hesabin kayitli olmali (QiskitRuntimeService.save_account ... bir kez).
  MOD = "ibm"  -> gercek donanim
  MOD = "test" -> yerel GURULTUSUZ Aer (devre kurulumunu kontrol icin, hizli)
"""
import collections, json, time
import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.quantum_info import SparsePauliOp

MOD = "ibm"
BACKEND_ADI = "ibm_kingston"   # tahminler bu islemcinin haritasiyla hesaplandi; None -> en az mesgul
N_KUBIT = 20
THETALAR = [0.2, 0.3]
ADIMLAR = [0, 4, 8]
HASSASIYET = 0.02
YAMA_SAYISI = 2

if MOD == "ibm":
    from qiskit_ibm_runtime import QiskitRuntimeService, EstimatorV2 as Estimator
    service = QiskitRuntimeService()
    backend = service.backend(BACKEND_ADI) if BACKEND_ADI else service.least_busy(operational=True, simulator=False, min_num_qubits=60)
    cmap = backend.coupling_map
else:
    from qiskit_ibm_runtime.fake_provider import FakeKingston
    from qiskit_aer import AerSimulator
    from qiskit_aer.primitives import EstimatorV2 as Estimator
    fb = FakeKingston(); backend = AerSimulator(); cmap = fb.coupling_map
print("backend:", backend.name)

E_all = sorted({tuple(sorted(e)) for e in cmap.get_edges()})
adj = collections.defaultdict(set)
for a, b in E_all: adj[a].add(b); adj[b].add(a)
def bfs_yama(start, yasak):
    p = [start]; fr = [start]
    while len(p) < N_KUBIT and fr:
        q = fr.pop(0)
        for r in sorted(adj[q]):
            if r not in p and r not in yasak and len(p) < N_KUBIT: p.append(r); fr.append(r)
    return p if len(p) == N_KUBIT else None
yamalar = []; kullanilan = set()
adaylar = [q for q in sorted(adj) if len(adj[q]) == 3]
for s in adaylar[::max(1, len(adaylar) // 6)]:                   # ciple yayilmis baslangiclar
    if len(yamalar) == YAMA_SAYISI: break
    if s in kullanilan or any(r in kullanilan for r in adj[s]): continue
    p = bfs_yama(s, kullanilan | {r for q in kullanilan for r in adj[q]})
    if p: yamalar.append(p); kullanilan |= set(p)

isler = []   # (yama_no, varyant, theta, t, devre)
bilgi = []
for yn, patch in enumerate(yamalar):
    ix = {q: i for i, q in enumerate(patch)}
    edges = [(ix[a], ix[b]) for a, b in E_all if a in ix and b in ix]
    deg = collections.Counter(); [deg.update([a, b]) for a, b in edges]
    d2 = [q for q in range(N_KUBIT) if deg[q] == 2]; d3 = [q for q in range(N_KUBIT) if deg[q] == 3]
    bilgi.append({"patch": patch, "edges": edges, "d2": d2, "d3": d3, "d1": [q for q in range(N_KUBIT) if deg[q] == 1]})
    print(f"yama {yn}: {patch}\n   derece dagilimi {sorted(collections.Counter(deg.values()).items())}")
    for var, zset in [("A", []), ("B", d2), ("D", d3)]:
        for th in THETALAR:
            for t in ADIMLAR:
                qc = QuantumCircuit(N_KUBIT)
                for _ in range(t):
                    for q in range(N_KUBIT): qc.rx(th, q)
                    for a, b in edges: qc.rzz(-np.pi / 2, a, b)
                    for q in zset: qc.rz(np.pi, q)
                isler.append((yn, var, th, t, qc))

gozlem = [SparsePauliOp.from_sparse_list([("Z", [q], 1.0)], num_qubits=N_KUBIT) for q in range(N_KUBIT)]
pubs = []
for (yn, var, th, t, qc) in isler:
    c = transpile(qc, backend=backend, initial_layout=yamalar[yn] if MOD == "ibm" else None, optimization_level=1, seed_transpiler=1)
    pubs.append((c, [o.apply_layout(c.layout) for o in gozlem]))
print("devre sayisi:", len(pubs))

if MOD == "ibm":
    est = Estimator(mode=backend); est.options.default_precision = HASSASIYET; est.options.resilience_level = 1
    job = est.run(pubs); print("is kimligi (job id):", job.job_id()); res = job.result()
else:
    res = Estimator().run(pubs, precision=HASSASIYET).result()

cikti = {"backend": backend.name, "yamalar": bilgi, "thetalar": THETALAR, "adimlar": ADIMLAR, "olcum": []}
print("\nortalama <Z> +- hata   [2 komsulu | 3 komsulu]")
for (yn, var, th, t, _), r in zip(isler, res):
    ev = np.array(r.data.evs, float); sd = np.array(r.data.stds, float)
    b = bilgi[yn]
    def ort(qs): return ev[qs].mean(), np.sqrt((sd[qs] ** 2).sum()) / len(qs)
    m2, s2 = ort(b["d2"]); m3, s3 = ort(b["d3"])
    cikti["olcum"].append({"yama": yn, "varyant": var, "theta": th, "adim": t, "evs": ev.tolist(), "stds": sd.tolist()})
    print(f"  yama {yn} {var} theta={th} adim {t}:  {m2:+.3f}+-{s2:.3f} | {m3:+.3f}+-{s3:.3f}")
fn = f"donma_v2_{backend.name}_{int(time.time())}.json"; json.dump(cikti, open(fn, "w"), indent=1)
print("\nkaydedildi:", fn, "\nBu dosyayi (ya da yukaridaki tabloyu) Claude'a gonder: tahminlerle karsilastirilacak.")
