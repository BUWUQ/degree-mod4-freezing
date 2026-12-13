"""
Symmetry-reduced exact stabilizer Renyi entropy M2 for the 2D transverse-field Ising model on Lx x Ly tori.
Runs on GPU with CuPy (xp = cupy) or on CPU with NumPy (xp = numpy); same code path.

H = - sum_<ij> Z_i Z_j - g sum_i X_i  (periodic), ground state by a restarted two-pass Lanczos,
M2 = -log2( 2^-n sum_{x,z} <X^x Z^z>^4 ).
Speed-ups:
  1. one Walsh-Hadamard transform per orbit of x under translations x point group x global flip;
  2. folding: f_x(y) = psi(y) psi(y^x) is invariant under y -> y^v for v in span{x, 1...1}, so each transform
     has size 2^(n-2) instead of 2^n (4x less work and memory);
  3. on GPU, CUDA kernels: shared-memory transform of the low bits + radix-4 passes (fewer memory sweeps).
Checkpoints let a long run resume after a disconnect.
"""
import json
import os
import time
import numpy as np

try:
    import cupy as cp
    xp = cp
    GPU = True
except Exception:          # no GPU / no cupy: run on CPU
    xp = np
    GPU = False


def to_host(a):
    return a.get() if GPU and hasattr(a, 'get') else np.asarray(a)


# ---------------------------------------------------------------- lattice
def site(x, y, Lx, Ly):
    return (x % Lx) + Lx * (y % Ly)


def lattice_perms(Lx, Ly):
    ops = [lambda x, y: (x, y), lambda x, y: (-x, y), lambda x, y: (x, -y), lambda x, y: (-x, -y)]
    if Lx == Ly:
        ops += [lambda x, y: (y, x), lambda x, y: (-y, x), lambda x, y: (y, -x), lambda x, y: (-y, -x)]
    perms = set()
    for op in ops:
        for tx in range(Lx):
            for ty in range(Ly):
                perms.add(tuple(site(*np.add(op(s % Lx, s // Lx), (tx, ty)), Lx, Ly) for s in range(Lx * Ly)))
    return [list(p) for p in perms]


def bonds(Lx, Ly):
    b = set()
    for y in range(Ly):
        for x in range(Lx):
            s = site(x, y, Lx, Ly)
            for t in (site(x + 1, y, Lx, Ly), site(x, y + 1, Lx, Ly)):
                if t != s:
                    b.add(tuple(sorted((s, t))))
    return sorted(b)


# ---------------------------------------------------------------- Hamiltonian and ground state
class TFIM:
    def __init__(self, Lx, Ly, g):
        self.n = n = Lx * Ly
        self.d = d = 2 ** n
        self.g = g
        idx = xp.arange(d, dtype=xp.int64)
        diag = xp.zeros(d, dtype=xp.float64)
        for a, b in bonds(Lx, Ly):
            diag -= 1.0 - 2.0 * (((idx >> a) & 1) ^ ((idx >> b) & 1)).astype(xp.float64)
        self.diag = diag
        self.idx = idx

    def matvec(self, v):
        out = self.diag * v
        for k in range(self.n):
            out -= self.g * v[self.idx ^ (1 << k)]
        return out


def lanczos_ground(H, m=120, seed=1, tol=1e-10, restarts=4):
    """restarted two-pass Lanczos; each restart starts from the previous eigenvector estimate"""
    rng = np.random.default_rng(seed)
    v0 = xp.asarray(rng.standard_normal(H.d))
    for _ in range(restarts + 1):
        psi, E0, res = _lanczos_pass(H, v0 / xp.linalg.norm(v0), m)
        if res < tol:
            break
        v0 = psi
    return psi, E0, res


def _lanczos_pass(H, v0, m):
    """two-pass Lanczos: pass 1 builds T, pass 2 rebuilds the Krylov vectors to form the eigenvector"""
    def sweep(coef=None):
        alphas, betas = [], []
        v_prev = xp.zeros_like(v0); v = v0.copy(); beta = 0.0
        acc = xp.zeros_like(v0) if coef is not None else None
        for j in range(m):
            if acc is not None:
                acc += coef[j] * v
            w = H.matvec(v) - beta * v_prev
            a = float(xp.dot(w, v)); w -= a * v
            alphas.append(a)
            beta = float(xp.linalg.norm(w)); betas.append(beta)
            if beta < 1e-12 or (coef is not None and j == len(coef) - 1):
                break
            v_prev, v = v, w / beta
        return alphas, betas, acc
    al, be, _ = sweep()
    k = len(al)
    T = np.diag(al) + np.diag(be[:k - 1], 1) + np.diag(be[:k - 1], -1)
    w, U = np.linalg.eigh(T)
    _, _, psi = sweep(coef=U[:, 0])
    psi /= xp.linalg.norm(psi)
    res = float(xp.linalg.norm(H.matvec(psi) - w[0] * psi))
    return psi, w[0], res


# ---------------------------------------------------------------- symmetry orbits of x
def orbit_reps(n, perms, flip=True):
    d = 2 ** n
    xs = xp.arange(d, dtype=xp.int64)
    canon = xs.copy()
    for p in perms:
        img = xp.zeros(d, dtype=xp.int64)
        for b in range(n):
            img |= ((xs >> b) & 1) << p[b]
        canon = xp.minimum(canon, img)
        if flip:
            canon = xp.minimum(canon, img ^ (d - 1))
        del img
    reps, counts = xp.unique(canon, return_counts=True)
    return to_host(reps), to_host(counts)


def symmetry_error(psi, n, perms):
    d = psi.size; xs = xp.arange(d, dtype=xp.int64); err = 0.0
    for p in perms[:10]:
        img = xp.zeros(d, dtype=xp.int64)
        for b in range(n):
            img |= ((xs >> b) & 1) << p[b]
        err = max(err, float(xp.abs(psi[img] - psi).max()))
    flip = xs ^ (d - 1)
    ef = min(float(xp.abs(psi[flip] - psi).max()), float(xp.abs(psi[flip] + psi).max()))
    return err, ef


# ---------------------------------------------------------------- Walsh-Hadamard
def fwht_inplace(a, n):
    """unnormalised Walsh-Hadamard transform, in place on a contiguous length-2^n array (reference version)"""
    h = 1
    for _ in range(n):
        a3 = a.reshape(-1, 2, h)
        u = a3[:, 0].copy()
        a3[:, 0] += a3[:, 1]
        a3[:, 1] = u - a3[:, 1]
        h *= 2
    return a


_CUDA_SRC = r"""
extern "C" __global__ void wht_shared(double* a, int logm) {
    extern __shared__ double s[];
    const int m = 1 << logm;
    const long long base = (long long)blockIdx.x * m;
    for (int i = threadIdx.x; i < m; i += blockDim.x) s[i] = a[base + i];
    __syncthreads();
    for (int h = 1; h < m; h <<= 1) {
        for (int t = threadIdx.x; t < (m >> 1); t += blockDim.x) {
            int i = (t / h) * 2 * h + (t % h);
            double u = s[i], v = s[i + h];
            s[i] = u + v; s[i + h] = u - v;
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < m; i += blockDim.x) a[base + i] = s[i];
}
extern "C" __global__ void wht_r4(double* a, long long h, long long nq) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nq) return;
    long long i = (t / h) * 4 * h + (t % h);
    double A = a[i], B = a[i + h], C = a[i + 2 * h], D = a[i + 3 * h];
    double s0 = A + B, s1 = A - B, s2 = C + D, s3 = C - D;
    a[i] = s0 + s2; a[i + h] = s1 + s3; a[i + 2 * h] = s0 - s2; a[i + 3 * h] = s1 - s3;
}
extern "C" __global__ void wht_r2(double* a, long long h, long long nh) {
    long long t = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= nh) return;
    long long i = (t / h) * 2 * h + (t % h);
    double u = a[i], v = a[i + h];
    a[i] = u + v; a[i + h] = u - v;
}
"""
FAST = False
LOGM = 11                     # 2^11 doubles = 16 KB shared memory per block
if GPU:
    try:
        _mod = cp.RawModule(code=_CUDA_SRC)
        _k_sh, _k_r4, _k_r2 = (_mod.get_function(k) for k in ("wht_shared", "wht_r4", "wht_r2"))
        _sum4 = cp.ReductionKernel('float64 x', 'float64 y', 'x*x*x*x', 'a + b', 'y = a', '0', 'sum4')
        FAST = True
    except Exception as e:
        print("CUDA cekirdegi derlenemedi, yavas yola dusuluyor:", e)


def fwht_fast(a, n):
    """GPU: low LOGM bits in shared memory, remaining bits two at a time (radix 4)"""
    N = 1 << n; T = 256
    lm = min(LOGM, n)
    _k_sh(((N >> lm),), (min(256, max(1, 1 << (lm - 1))),), (a, np.int32(lm)), shared_mem=8 << lm)
    h = 1 << lm
    while h < N:
        if 4 * h <= N:
            nq = N >> 2
            _k_r4(((nq + T - 1) // T,), (T,), (a, np.int64(h), np.int64(nq))); h *= 4
        else:
            nh = N >> 1
            _k_r2(((nh + T - 1) // T,), (T,), (a, np.int64(h), np.int64(nh))); h *= 2
    return a


def fwht(a, n):
    return fwht_fast(a, n) if FAST else fwht_inplace(a, n)


def sum4(a):
    return float(_sum4(a)) if FAST else float(xp.sum((a * a) ** 2))


def self_check():
    """GPU kernels must agree with the reference transform; otherwise fall back to the reference"""
    global FAST
    if not FAST:
        return True
    for n in (1, 5, 11, 12, 13, 16, 19):
        v = xp.asarray(np.random.default_rng(n).standard_normal(1 << n))
        err = float(xp.abs(fwht_fast(v.copy(), n) - fwht_inplace(v.copy(), n)).max())
        s_err = abs(sum4(v) - float(xp.sum(v ** 4)))
        if err > 1e-9 * (1 << n) or s_err > 1e-9 * (1 << n):
            print(f"UYARI: hizli cekirdek referansla uyusmadi (n={n}), yavas yola dusuluyor"); FAST = False
            return False
    return True


# ---------------------------------------------------------------- folding
# f_x(y) = psi(y) psi(y^x) is invariant under y -> y^v for every v in V = span{x, 11..1} (global flip symmetry).
# Its WHT vanishes off V-perp and equals 2^r * WHT_{n-r}(g) there, where g is f restricted to y with zeros at the
# r pivot bits of a reduced-echelon basis of V.
def fold_pivots(x, n):
    full = (1 << n) - 1; basis = []
    for v in (x, full):
        for b, p in basis:
            if (v >> p) & 1:
                v ^= b
        if v == 0:
            continue
        p = (v & -v).bit_length() - 1
        basis = [(b ^ v if (b >> p) & 1 else b, q) for b, q in basis]
        basis.append((v, p))
    return sorted(p for _, p in basis)


def y0_index(idx, n, piv):
    """indices y with zero bits at the pivots, in increasing order (a strided view of idx)"""
    shape, sl, prev = [], [], n
    for p in sorted(piv, reverse=True):
        shape += [1 << (prev - p - 1), 2]; sl += [slice(None), 0]; prev = p
    shape.append(1 << prev); sl.append(slice(None))
    return idx.reshape(shape)[tuple(sl)].ravel()


# ---------------------------------------------------------------- M2 with checkpoints
def m2_sym(psi, n, reps, counts, report_every=0, ckpt=None, ckpt_key=None, ckpt_every=120.0):
    idx = xp.arange(psi.size, dtype=xp.int64)
    tot, start = 0.0, 0
    if ckpt and os.path.exists(ckpt):
        st = json.load(open(ckpt))
        if st.get("key") == ckpt_key:
            tot, start = st["tot"], st["i"]
            print(f"    kayit bulundu: {start}/{len(reps)} temsilciden devam ediliyor", flush=True)
    t0 = time.time(); tlast = t0
    for i in range(start, len(reps)):
        x = int(reps[i]); piv = fold_pivots(x, n); r = len(piv)
        y0 = y0_index(idx, n, piv)
        g = psi[y0] * psi[y0 ^ x]
        fwht(g, n - r)
        tot += float(counts[i]) * (16.0 ** r) * sum4(g)
        done = i + 1 - start
        if report_every and done % report_every == 0:
            el = time.time() - t0
            print(f"    {i+1}/{len(reps)} temsilci, {el:.0f}s, tahmini kalan {el/done*(len(reps)-i-1):.0f}s", flush=True)
        if ckpt and time.time() - tlast > ckpt_every:
            with open(ckpt + ".tmp", "w") as fh:
                json.dump({"key": ckpt_key, "i": i + 1, "tot": tot}, fh)
            os.replace(ckpt + ".tmp", ckpt)
            tlast = time.time()
    if ckpt:
        with open(ckpt, "w") as fh:
            json.dump({"key": ckpt_key, "i": len(reps), "tot": tot}, fh)
    return -np.log2(tot / psi.size)


def run(Lx, Ly, g, report_every=0, ckpt=None):
    n = Lx * Ly
    self_check()
    t = time.time(); H = TFIM(Lx, Ly, g); psi, E0, res = lanczos_ground(H); tg = time.time() - t
    del H
    perms = lattice_perms(Lx, Ly)
    es, ef = symmetry_error(psi, n, perms)
    t = time.time(); reps, counts = orbit_reps(n, perms); to = time.time() - t
    mode = ('GPU' + (' hizli' if FAST else '')) if GPU else 'CPU'
    print(f"{Lx}x{Ly} (n={n}) g={g} [{mode}]: E0/n={E0/n:.8f}, Lanczos kalinti={res:.1e} ({tg:.1f}s), "
          f"simetri hatasi {es:.1e}/{ef:.1e}, |G|={len(perms)}x2, temsilci {len(reps)}/{2**n} ({to:.1f}s)", flush=True)
    t = time.time()
    M2 = m2_sym(psi, n, reps, counts, report_every, ckpt, f"{Lx}x{Ly}@{g}/{len(reps)}")
    tm = time.time() - t
    print(f"  M2={M2:.10f}  M2/n={M2/n:.6f}  sure={tm:.1f}s", flush=True)
    return M2


if __name__ == '__main__':
    import sys
    run(int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]))
