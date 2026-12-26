# The exact quantum query complexity of every four-bit Boolean function, with exact certificates

Jason Devers ([ORCID 0009-0004-0055-9020](https://orcid.org/0009-0004-0055-9020))

DOI: [10.5281/zenodo.25015833](https://doi.org/10.5281/zenodo.25015833) (all versions; v1.1.0 is [10.5281/zenodo.25080917](https://doi.org/10.5281/zenodo.25080917))

v1.1.0 adds a certified uniform random sample of 120 five-bit functions (Section 6.1).

Montanaro, Jozsa and Mitchison computed the exact quantum query complexity Q_E of every Boolean function on four bits by semidefinite programming, but their table is numerical: a solver that reports success probability above 0.999 does not prove that an exact algorithm exists, and a five-bit example shows that near-exact algorithms do occur. We prove the whole table. For each of the 222 NPN classes of four-bit functions we give matching lower and upper bounds, each backed by a certificate checked in exact rational arithmetic. Lower bounds come from the polynomial method, from sum-of-squares certificates, and from rational dual solutions of the Barnum-Saks-Szegedy semidefinite program. Upper bounds come from decision trees over bits and two-bit parities, and from rational feasible points of the same program, found by facial reduction onto low-degree Fourier characters. Two checkers that share no code accept every certificate, and every value in the numerical table is confirmed. As a consequence, the characterization by Ye, Yang and Huang of the 27 nondegenerate functions with Q_E = 2, which assumed the numerical four-bit table, holds unconditionally. We also rederive its five- and six-bit cases by exhaustive computation and note two minor corrections. Finally, a one-query hybrid upper bound built on the proven table, together with the same kinds of certificates, determines Q_E for all of the first 200 five-bit NPN classes in order of least truth table. A uniform random sample of 120 five-bit functions also has Q_E proven, 111 at 3 and 9 at 4. All certificates and both checkers are included as ancillary files.

## Contents

- `paper.pdf`: the paper
- `source/`: LaTeX source (`main.tex`, with `main.bbl`)
- `anc/`: every certificate and the two independent exact checkers; `anc/README` says how to run them

Built from source revision 4ad6001. Text and figures are licensed CC BY 4.0
(https://creativecommons.org/licenses/by/4.0/).
