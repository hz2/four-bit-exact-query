"""Extended precision solve of the reduced BSS face problem with SDPA-GMP.

The face problem of `bss_face` maximizes a margin m with Y[t][i] - m I PSD, where the Gram matrices
M[t][i] = W[t][i]^T Y[t][i] W[t][i] satisfy the BSS linear equalities. The equalities are solved
exactly first (`bss_face._rref`), so the SDP has only free variables u and m and one LMI per block:

    Y(u) - m I >= 0,   1 - m >= 0,   maximize m.

This is SDPA's native form (min c^T x s.t. sum F_k x_k - F_0 >= 0, with c_m = -1) and never gives
the solver dependent constraints. The solver is the static `sdpa_gmp` binary, found through the
SDPA_GMP environment variable or PATH; `nix build .#sdpa-gmp` provides it.

Rounding: kernel directions of the solved Y blocks are found with mpmath at the solver precision
and rounded to rationals with small denominators, the way `bss_face.reduce` does in double.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from decimal import Decimal, localcontext
from fractions import Fraction
from pathlib import Path

import mpmath

from . import bss_face


class Problem:
    """The exact affine parametrization of the face and its SDPA encoding."""

    def __init__(self, table, n, face):
        self.table, self.n, self.face = table, n, face
        self.ws, self.index, rows, rhs = bss_face._system(table, n, face)
        self.pivots = bss_face._rref(rows, rhs)
        if self.pivots is None:
            raise ValueError("the face has no point satisfying the linear constraints")
        self.free = [k for k in range(len(self.index)) if k not in self.pivots]
        self.var = {k: v + 1 for v, k in enumerate(self.free)}  # SDPA matrix number of u_k
        self.margin_var = len(self.free) + 1
        self.blocks = [(t, i) for t in range(face.t) for i in range(n + 1) if len(self.ws[t][i])]

    def affine(self, key):
        """Return (constant, {free key: coefficient}) with z[key] = constant + sum coef * u."""
        if key in self.pivots:
            row, b = self.pivots[key]
            return b, {k: -c for k, c in row.items() if k != key}
        return Fraction(0), {key: Fraction(1)}

    def entries(self):
        """Yield (matrix, block, i, j, value) lines of the SDPA file, 1-based."""
        for bi, (t, i) in enumerate(self.blocks, 1):
            size = len(self.ws[t][i])
            for a in range(size):
                for b in range(a, size):
                    const, coefs = self.affine(self.index[(t, i, a, b)])
                    if const:
                        yield 0, bi, a + 1, b + 1, -const
                    for k, c in coefs.items():
                        yield self.var[k], bi, a + 1, b + 1, c
                if True:
                    yield self.margin_var, bi, a + 1, a + 1, Fraction(-1)
        last = len(self.blocks) + 1
        yield 0, last, 1, 1, Fraction(-1)
        yield self.margin_var, last, 1, 1, Fraction(-1)

    def write(self, path, digits=80):
        sizes = [len(self.ws[t][i]) for t, i in self.blocks] + [1]
        with localcontext() as ctx, open(path, "w") as out:
            ctx.prec = digits
            out.write(f"{self.margin_var}\n{len(sizes)}\n{' '.join(map(str, sizes))}\n")
            out.write(" ".join(["0"] * (self.margin_var - 1) + ["-1"]) + "\n")
            for m, b, i, j, v in self.entries():
                text = str(v.numerator) if v.denominator == 1 else str(
                    Decimal(v.numerator) / Decimal(v.denominator))
                out.write(f"{m} {b} {i} {j} {text}\n")

    def values(self, x):
        """Free variables x (mpf, SDPA order) to the Y blocks, as mp matrices in the int basis."""
        u = {k: x[v - 1] for k, v in self.var.items()}
        z = {}
        for key in self.index.values():
            const, coefs = self.affine(key)
            z[key] = mpmath.mpf(const.numerator) / const.denominator + sum(
                (mpmath.mpf(c.numerator) / c.denominator) * u[k] for k, c in coefs.items())
        ys = {}
        for t, i in self.blocks:
            size = len(self.ws[t][i])
            y = mpmath.zeros(size, size)
            for a in range(size):
                for b in range(a, size):
                    y[a, b] = y[b, a] = z[self.index[(t, i, a, b)]]
            ys[(t, i)] = y
        return ys


def write_params(path, precision, eps, iterations, lam):
    fmt = "%+.Fe"
    path.write_text(
        f"{iterations} unsigned int maxIteration;\n{eps} double epsilonStar;\n"
        f"{lam} double lambdaStar;\n2.0 double omegaStar;\n-1.0e+10 double lowerBound;\n"
        f"1.0e+10 double upperBound;\n0.1 double betaStar;\n0.3 double betaBar;\n"
        f"0.9 double gammaStar;\n{eps} double epsilonDash;\n{precision} precision\n"
        f"{fmt} xPrint\n{fmt} XPrint\n{fmt} YPrint\n{fmt} infPrint\n")


def run_solver(problem, precision, eps, iterations=200, lam=1e3, workdir=None, log=None):
    """Solve and return (phase, margin, x as mpf list, seconds)."""
    binary = os.environ.get("SDPA_GMP") or shutil.which("sdpa_gmp")
    if not binary:
        raise RuntimeError("sdpa_gmp not found; set SDPA_GMP or run `nix build .#sdpa-gmp`")
    work = Path(workdir or tempfile.mkdtemp(prefix="bss_sdpa_"))
    work.mkdir(parents=True, exist_ok=True)
    problem.write(work / "p.dat-s")
    write_params(work / "p.param", precision, eps, iterations, lam)
    start = time.time()
    done = subprocess.run([binary, "-ds", str(work / "p.dat-s"), "-o", str(work / "p.out"),
                           "-p", str(work / "p.param")], capture_output=True, text=True)
    seconds = time.time() - start
    if log:
        Path(log).write_text(done.stdout + done.stderr)
    text = (work / "p.out").read_text()
    phase = re.search(r"phase\.value\s*=\s*(\S+)", text).group(1)
    with mpmath.workprec(precision + 64):
        x = re.search(r"xVec\s*=\s*\n?\s*\{(.*?)\}", text, re.S).group(1)
        x = [mpmath.mpf(s) for s in x.replace("\n", " ").split(",") if s.strip()]
    return phase, x[problem.margin_var - 1], x[:problem.margin_var - 1], seconds


def face_basis(problem, ys, t, i):
    """Y block of layer t, slot i in the face's own (fractional row) basis, as an mp matrix."""
    face = problem.face
    size = len(problem.ws[t][i])
    scale = []
    for a in range(size):
        x = next(x for x in range(1 << problem.n) if face.w[t][i][a][x])
        scale.append(mpmath.mpf(problem.ws[t][i][a][x]) / mpmath.mpf(
            face.w[t][i][a][x].numerator) * face.w[t][i][a][x].denominator)
    return mpmath.matrix([[ys[(t, i)][a, b] * scale[a] * scale[b] for b in range(size)]
                          for a in range(size)])


def kernel(y, tol):
    """Eigenvalues and the eigenvectors of a symmetric mp matrix below tol."""
    vals, vecs = mpmath.eigsy(y)
    order = sorted(range(len(vals)), key=lambda k: vals[k])
    low = [k for k in order if vals[k] < tol]
    return [vals[k] for k in order], [[vecs[r, k] for r in range(len(vals))] for k in low]


def round_kernel(vectors, limit, tol):
    """Round the span of mp vectors to rational vectors via RREF; None if any entry is off."""
    rank = len(vectors)
    m = mpmath.matrix(vectors)
    cols, row = [], 0
    for c in sorted(range(m.cols), key=lambda c: -max(abs(m[r, c]) for r in range(rank))):
        if row == rank:
            break
        p = max(range(row, rank), key=lambda r: abs(m[r, c]))
        if abs(m[p, c]) < mpmath.mpf("0.05"):
            continue
        for k in range(m.cols):
            m[row, k], m[p, k] = m[p, k], m[row, k]
        lead = m[row, c]
        for k in range(m.cols):
            m[row, k] /= lead
        for r in range(rank):
            if r != row:
                f = m[r, c]
                for k in range(m.cols):
                    m[r, k] -= f * m[row, k]
        cols.append(c)
        row += 1
    out, worst = [], mpmath.mpf(0)
    for r in range(row):
        vec = []
        for k in range(m.cols):
            q = Fraction(int(mpmath.nint(m[r, k] * 10**30)), 10**30).limit_denominator(limit)
            worst = max(worst, abs(m[r, k] - mpmath.mpf(q.numerator) / q.denominator))
            vec.append(q)
        out.append(vec)
    return (out, worst) if worst <= tol else (None, worst)


def quad(y, v):
    """v^T Y v for a rational vector v and an mp matrix Y."""
    w = mpmath.matrix([mpmath.mpf(q.numerator) / q.denominator for q in v])
    return (w.T * y * w)[0]


def shrink(face, t, i, vectors, n):
    """Remove the rational kernel vectors from slot (t, i) of the face."""
    keep = bss_face.complement(vectors, len(face.w[t][i]))
    w = face.w[t][i]
    face.w[t][i] = [[sum(k[a] * w[a][x] for a in range(len(w))) for x in range(1 << n)]
                    for k in keep]


def to_fraction(v):
    """The exact rational value of an mpf, so the finish sees every solver digit."""
    sign, man, exp, _ = v._mpf_
    return (-1) ** sign * Fraction(man) * Fraction(2) ** exp


def reduce_hp(table, n, T, precision, eps, limit=256, threshold="1e-9", rounds=8, log=print,
              work=None):
    """Facial reduction with extended precision kernels; return (face, ys, stats) or None ys."""
    mpmath.mp.prec = precision + 64
    gap = mpmath.mpf(10) ** (-precision * 0.1)  # eigenvalue cutoff for the kernel
    face, stats = bss_face.Face(n, T), []
    for rnd in range(rounds):
        problem = Problem(table, n, face)
        phase, margin, x, secs = run_solver(problem, precision, eps, workdir=work and f"{work}/r{rnd}",
                                            log=None)
        ys = problem.values(x)
        entry = {"round": rnd, "phase": phase, "margin": mpmath.nstr(margin, 8), "seconds": secs,
                 "free": len(problem.free), "sizes": [len(problem.ws[t][i]) for t, i in problem.blocks],
                 "kernels": []}
        log(f"round {rnd}: {phase} margin {entry['margin']} {secs:.1f}s")
        stats.append(entry)
        if margin > mpmath.mpf(threshold):
            blocks = [[face_basis(problem, ys, t, i) if len(problem.ws[t][i]) else []
                       for i in range(n + 1)] for t in range(T)]
            lists = [[[[to_fraction(b[a, c]) for c in range(b.cols)] for a in range(b.rows)] if b != [] else []
                      for b in layer] for layer in blocks]
            return face, lists, blocks, stats
        changed = False
        for t, i in problem.blocks:
            y = face_basis(problem, ys, t, i)
            vals, null = kernel(y, gap)
            if not null:
                continue
            exact, worst = round_kernel(null, limit, mpmath.mpf(1) / (100 * limit**2))
            rec = {"t": t, "i": i, "dim": len(null), "worst_rounding": mpmath.nstr(worst, 4),
                   "max_eig_kernel": mpmath.nstr(max(vals[:len(null)]), 4),
                   "min_eig_rest": mpmath.nstr(vals[len(null)], 4) if len(vals) > len(null) else None}
            if exact is not None:
                rec["max_denominator"] = max(q.denominator for v in exact for q in v)
                rec["max_vTYv"] = mpmath.nstr(max(abs(quad(y, v)) / sum(q * q for q in v) for v in exact), 4)
                shrink(face, t, i, exact, n)
                changed = True
            entry["kernels"].append(rec)
            log(f"  layer {t + 1} slot {i}: {rec}")
        if not changed:
            return face, None, None, stats
    return face, None, None, stats


def certify_hp(table, n, T, precision, eps, scale=10**30, **kw):
    """Return (certificate or None, stats): exact Gram matrices proving Q_E <= T.

    Y reaches the exact finish as exact rationals and is rounded at 30 digits: the pivots amplify
    the rounding by about 1e9, so 16 digits left a margin of 4e-7 unprovable (066bb5e4).
    """
    face, ys, _, stats = reduce_hp(table, n, T, precision, eps, **kw)
    if ys is None:
        return None, stats
    return bss_face.certify_from(table, n, face, ys, scale), stats


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("table", help="truth table, hex")
    ap.add_argument("-n", type=int, default=5)
    ap.add_argument("-T", type=int, default=3)
    ap.add_argument("--precision", type=int, default=100)
    ap.add_argument("--eps", default="1e-20")
    ap.add_argument("--iterations", type=int, default=200)
    ap.add_argument("--limit", type=int, default=256, help="max denominator when rounding kernels")
    ap.add_argument("--rounds", type=int, default=8, help="facial reduction rounds")
    ap.add_argument("--threshold", default="1e-9", help="margin that counts as strictly feasible")
    ap.add_argument("--scale", type=int, default=30, help="decimal digits kept when rounding Y")
    ap.add_argument("--work", help="directory for the SDPA files")
    ap.add_argument("--reduce", action="store_true", help="run facial reduction and certify")
    ap.add_argument("--stats", help="write reduction statistics here (json)")
    ap.add_argument("--certificate", default="cert.json", help="where --reduce writes the certificate")
    args = ap.parse_args()
    table = int(args.table, 16)
    mpmath.mp.prec = args.precision + 64
    if args.reduce:
        cert, stats = certify_hp(table, args.n, args.T, args.precision, args.eps, work=args.work,
                                  limit=args.limit, rounds=args.rounds, threshold=args.threshold,
                                  scale=10**args.scale)
        out = {"table": args.table, "n": args.n, "T": args.T, "precision": args.precision,
               "eps": args.eps, "stats": stats, "certified": cert is not None}
        if args.stats:
            Path(args.stats).write_text(json.dumps(out, indent=1))
        if cert is not None:
            record = {"table": args.table, "n": args.n, "t": args.T, "kind": "bss_feasible_point",
                      "w": cert["w"],
                      "y": [[[[str(v) for v in r] for r in y] for y in layer] for layer in cert["y"]]}
            Path(args.certificate).write_text(json.dumps(record))
        import resource

        mib = 1 / 1024
        print(f"peak rss: python {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * mib:.0f} MiB, "
              f"sdpa_gmp {resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * mib:.0f} MiB")
        print("certified" if cert else "not certified")
        return
    t0 = time.time()
    problem = Problem(table, args.n, bss_face.Face(args.n, args.T))
    print(f"build {time.time() - t0:.1f}s free={len(problem.free)} blocks={len(problem.blocks)}",
          flush=True)
    phase, margin, x, secs = run_solver(problem, args.precision, args.eps, args.iterations,
                                        workdir=args.work, log=(args.work or ".") + "/solver.log")
    import resource

    peak = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 1024
    print(f"solver peak rss {peak:.0f} MiB")
    print(f"phase={phase} margin={mpmath.nstr(margin, 12)} solve={secs:.1f}s")
    ys = problem.values(x)
    for (t, i), y in sorted(ys.items()):
        vals = mpmath.eigsy(y, eigvals_only=True)
        print(t, i, [mpmath.nstr(v, 4) for v in sorted(vals)[:5]])


if __name__ == "__main__":
    main()
