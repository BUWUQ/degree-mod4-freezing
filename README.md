# Degree-mod-4 freezing in IBM-type kicked Ising circuits

**Author:** Batuhan Akbal (Istanbul) · **Date:** 13 December 2026 · **License:** MIT

A simple rule predicts when the kicked Ising circuit of IBM's 2023 "utility" experiment
(Kim et al., *Nature* **618**, 500 (2023)) stays *frozen* or *melts* at small transverse field.
It depends only on the **number of neighbours of each qubit modulo 4**. We confirm the rule with
exact simulations of up to 25 qubits and on IBM quantum hardware (`ibm_kingston`), using
predictions that were recorded before the hardware runs.

## The circuit

Each Floquet step applies `RX(θ)` to every qubit, then `RZZ(−π/2)` to every edge of the
coupling graph, starting from `|0…0⟩`. At small θ = ε the circuit is close to the Clifford point θ = 0.

## The rule

The ZZ layer `C` is Clifford. Rewriting `U^t = C^t · Π_k exp(−iε/2 Σ_i C^{−k} X_i C^{k})`:

* `C^{−1} X_i C` acts on `|0⟩` as `i^{d_i} |e_i⟩`, where `d_i` is the degree of qubit `i`.
* `C²` flips the sign of `X_i` when `d_i` is odd.

To leading order in ε, the relevant amplitude of qubit i after t steps is
`a_d(t) = Σ_{k<t} (−1)^{d⌊k/2⌋} · (i^d if k is odd, else 1)`. This gives

* **magnetization:** `⟨Z_i⟩(t) ≈ 1 − (ε²/2) |a_{d_i}(t)|²`
* **magic (2nd stabilizer Rényi entropy):** `M₂(t) ≈ (ε²/ln 2) Σ_i |a_{d_i}(t)|²`

| degree d mod 4 | `|a_d(t)|²` for t = 1, 2, 3, 4, … | behaviour |
|---|---|---|
| 0 (square lattice, torus) | 1, 4, 9, 16, … (= t²) | coherent growth → **melting** |
| 2 (ring, most heavy-hex qubits) | 1, 0, 1, 0, … | cancellation → **frozen** |
| odd (1, 3) | 1, 2, 1, 0, … | resets every 4 steps → **frozen** |

IBM's heavy-hex processors have no degree-4 qubits. **At small θ the circuit is therefore frozen
at leading order.** This explains the near-unit magnetization seen numerically in classical
simulations of the experiment at small field.

### What is new and what is not
* The leading-order magic formula `M₂ ≈ (θ²/ln 2)·F_Q` at stabilizer states is **Theorem 1 of
  Jha & Gadge, arXiv:2607.14222 (2026)**. We derived our special case independently and later
  found that it is contained in their theorem.
* Rewriting the circuit by pulling the Clifford layers through the rotations follows
  Begušić, Hejazi & Chan (Clifford perturbation theory, arXiv:2306.04797).
* The cancellation is related in spirit to "Floquet freezing" (arXiv:2603.23493).
* **Our contribution:** the degree-mod-4 rule for arbitrary graphs and its application to IBM's
  heavy-hex circuit. We also designed and ran the hardware test below. We did not find these
  elsewhere, but a literature search can never be exhaustive.

## Numerical checks (exact state vector, `code/`)
* Small-ε exact results converge to the predicted `S(t)` and `⟨Z⟩(t)` on tori, rings and
  IBM-Eagle/Heron subgraphs.
* 20 qubits, ε = 0.2, ⟨Z⟩ after 40 steps:

  | graph | ⟨Z⟩ | state |
  |---|---|---|
  | ring, d = 2 | 0.93 | frozen |
  | ring, d = 4 | 0.01 | melted |
  | ring, d = 6 | 0.94 | frozen |
  | ring, d = 8 | 0.04 | melted |
  | triangular lattice, d = 6 | 0.94 | frozen |

  Freezing follows d mod 4, not connectivity.

## Hardware test (`experiments/`, `data/`)
A virtual `Z` gate on a qubit adds 2 to its effective degree, because `RZZ(−π) ∝ Z⊗Z`.
On IBM hardware `RZ` is a virtual frame change and adds no error. We compared three circuits:

* **A:** the original circuit. Prediction: frozen.
* **B:** A plus a `Z` on degree-2 qubits each step. These qubits get effective degree 4.
  Prediction: they melt.
* **D (control):** A plus a `Z` on degree-3 qubits each step. Their effective degree becomes 5,
  which is still odd. Prediction: nothing melts.

Results on `ibm_kingston`, two separate 20-qubit patches, mean ⟨Z⟩ of degree-2 qubits
at θ = 0.3, 8 steps:

| | patch 0 (prediction → hardware) | patch 1 (prediction → hardware) |
|---|---|---|
| A | 0.945 → 0.871 ± 0.004 | 0.952 → 0.867 ± 0.004 |
| **B** | **−0.260 → −0.189 ± 0.006** | **−0.486 → −0.335 ± 0.006** |
| D | 0.936 → 0.866 ± 0.004 | 0.943 → 0.853 ± 0.004 |

All three pre-registered criteria hold for both patches and both angles (θ = 0.2, 0.3):

* B melts.
* D ≈ A (within 0.014).
* The degree-3 control qubits are unchanged.

Full tables are in `data/hardware_v1_ibm_kingston.csv` and `data/hardware_v2_ibm_kingston.csv`.
Hardware noise lowers |⟨Z⟩| by about 0.03–0.15 compared with the noiseless predictions.

## Reproduce
```bash
pip install numpy qiskit qiskit-ibm-runtime qiskit-aer
python code/fisher_graph.py      # rule vs. exact Pauli tracking (tori)
python code/pauli_phase.py       # phase-tracked Pauli algebra checks
python code/exact_graph.py       # small-ε exact checks on rings / IBM subgraphs
python code/zflip.py             # A/B/C circuits, 20-qubit heavy-hex patch
python experiments/ibm_freeze_v2.py   # set MOD="test" for local noiseless run; MOD="ibm" for hardware
```

## Acknowledgments
We used IBM Quantum services for this work. The views expressed are those of the author
and do not reflect the official policy or position of IBM or the IBM Quantum team.
Analysis, code and text were developed with the assistance of Claude (Anthropic), an AI model.
All results were checked numerically and on hardware.

---
**Türkçe özet:** IBM'in 2023 deneyindeki devre, küçük alanda her kübitin komşu sayısının
4'e bölümünden kalana göre ya "donar" ya da "erir". Komşu sayısı 4'ün katıysa erir, değilse donar.
IBM işlemcilerinde 4 komşulu kübit olmadığı için devre donuk kalır. Kuralı 25 kübite kadar
kesin simülasyonla ve IBM'in `ibm_kingston` kuantum bilgisayarında, önceden kaydedilmiş
tahminlerle doğruladık.
