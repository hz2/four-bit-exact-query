"""Barnum-Saks-Szegedy zero-error semidefinite program."""

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cvxpy as cp
import numpy as np

from .boolean import and_restriction_bound, deterministic


@dataclass
class Result:
    queries: int
    status: str
    tolerance: float
    residual: float
    certificate: str | None
    lower_certificate: str | None = None


def solve(table, n, queries, certificate=None, tolerance=1e-7):
    """Decide a query bound and optionally store feasible primal matrices."""
    if not 1 <= n <= 5 or queries < 0:
        raise ValueError("invalid n or query count")
    size = 1 << n
    values = np.array([(table >> x) & 1 for x in range(size)])
    if queries == 0:
        feasible = bool(np.all(values == values[0]))
        return Result(0, "feasible" if feasible else "infeasible", tolerance, 0.0, None)
    signs = [np.ones((size, size))]
    for bit in range(n):
        phase = 1 - 2 * np.array([(x >> bit) & 1 for x in range(size)])
        signs.append(np.outer(phase, phase))
    matrices = [[cp.Variable((size, size), symmetric=True) for _ in range(n + 1)]
                for _ in range(queries)]
    constraints = [matrix >> 0 for row in matrices for matrix in row]
    constraints.append(sum(matrices[0]) == np.ones((size, size)))
    for step in range(1, queries):
        constraints.append(sum(matrices[step]) == sum(
            cp.multiply(signs[bit], matrices[step - 1][bit])
            for bit in range(n + 1)
        ))
    final = sum(cp.multiply(signs[bit], matrices[-1][bit])
                for bit in range(n + 1))
    different = np.not_equal.outer(values, values)
    constraints.append(final[different] == 0)
    problem = cp.Problem(cp.Minimize(0), constraints)
    try:
        problem.solve(solver="SCS", eps=tolerance, max_iters=10000)
    except cp.SolverError:
        pass
    if problem.status not in (cp.OPTIMAL, cp.INFEASIBLE):
        try:
            problem.solve(solver="CLARABEL", tol_gap_abs=tolerance,
                          tol_gap_rel=tolerance, tol_feas=tolerance)
        except cp.SolverError:
            return Result(queries, "unknown", tolerance, float("nan"), None)
    if problem.status == cp.INFEASIBLE:
        dual_path = None
        if certificate is not None and problem.solver_stats.solver_name == "SCS":
            data, _, _ = problem.get_problem_data(cp.SCS)
            ray = problem.solver_stats.extra_stats["y"]
            aty = float(np.max(np.abs(data["A"].T @ ray)))
            bty = float(data["b"] @ ray)
            if aty <= 10 * tolerance and bty < -1 + 10 * tolerance:
                dual_path = Path(certificate).with_name(Path(certificate).stem + "-dual.npz")
                dual_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(dual_path, ray=ray, n=n, table=table,
                                    queries=queries, tolerance=tolerance,
                                    aty=aty, bty=bty,
                                    res_infeas=problem.solver_stats.extra_stats["info"]["res_infeas"])
        return Result(queries, "infeasible", tolerance, float("nan"), None,
                      str(dual_path) if dual_path else None)
    if problem.status not in (cp.OPTIMAL, cp.OPTIMAL_INACCURATE):
        return Result(queries, "unknown", tolerance, float("nan"), None)
    arrays = [[np.asarray(matrix.value) for matrix in row] for row in matrices]
    residuals = [np.max(np.abs(sum(arrays[0]) - 1))]
    for step in range(1, queries):
        residuals.append(np.max(np.abs(sum(arrays[step]) - sum(
            signs[bit] * arrays[step - 1][bit] for bit in range(n + 1)
        ))))
    gram = sum(signs[bit] * arrays[-1][bit] for bit in range(n + 1))
    residuals.append(np.max(np.abs(gram[different])) if np.any(different) else 0)
    residuals.extend(max(0.0, -np.linalg.eigvalsh(a)[0]) for row in arrays for a in row)
    residual = float(max(residuals))
    if residual > 10 * tolerance:
        return Result(queries, "unknown", tolerance, residual, None)
    if certificate is not None:
        certificate = Path(certificate)
        certificate.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(certificate, matrices=np.array(arrays), n=n,
                            table=table, queries=queries, tolerance=tolerance,
                            residual=residual)
    return Result(queries, "feasible", tolerance, residual,
                  str(certificate) if certificate is not None else None)


def exact(table, n, certificate_dir=None, tolerance=1e-7):
    """Search query counts, stopping at the deterministic upper bound."""
    upper = deterministic(table, n)
    lower_certificate = None
    for queries in range(and_restriction_bound(table, n), upper):
        path = None
        if certificate_dir is not None:
            path = Path(certificate_dir) / f"n{n}-{table:0{(1 << n) // 4}x}-t{queries}.npz"
        result = solve(table, n, queries, path, tolerance)
        if result.status == "feasible":
            result.lower_certificate = lower_certificate
            return result
        if result.status == "unknown":
            return result
        lower_certificate = result.lower_certificate
    path = None
    if certificate_dir is not None and upper:
        path = Path(certificate_dir) / f"n{n}-{table:0{(1 << n) // 4}x}-t{upper}.npz"
        deterministic_certificate(table, n, path)
    return Result(upper, "deterministic", tolerance, 0.0,
                  str(path) if path else None, lower_certificate)


def deterministic_certificate(table, n, path):
    """Construct exact BSS matrices from an optimal decision tree."""
    size = 1 << n
    values = tuple((table >> x) & 1 for x in range(size))

    @lru_cache(maxsize=None)
    def strategy(group):
        if all(values[x] == values[group[0]] for x in group):
            return 0, None
        choices = []
        for bit in range(n):
            zero = tuple(x for x in group if not (x >> bit) & 1)
            one = tuple(x for x in group if (x >> bit) & 1)
            if zero and one:
                choices.append((1 + max(strategy(zero)[0], strategy(one)[0]), bit))
        return min(choices)

    depth, _ = strategy(tuple(range(size)))
    if depth != deterministic(table, n):
        raise AssertionError("decision tree depth mismatch")
    matrices = np.zeros((depth, n + 1, size, size))
    groups = [tuple(range(size))]
    for step in range(depth):
        next_groups = []
        for group in groups:
            _, bit = strategy(group)
            block = np.ix_(group, group)
            if bit is None:
                matrices[step, 0][block] = 1
                next_groups.append(group)
            else:
                matrices[step, 0][block] = 0.5
                matrices[step, bit + 1][block] = 0.5
                next_groups.extend((tuple(x for x in group if not (x >> bit) & 1),
                                    tuple(x for x in group if (x >> bit) & 1)))
        groups = next_groups
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, matrices=matrices, n=n, table=table,
                        queries=depth, tolerance=0.0, residual=0.0)


def verify_primal(path):
    """Return the largest BSS equality or PSD residual in a stored primal."""
    with np.load(path) as data:
        matrices = data["matrices"]
        n = int(data["n"])
        table = int(data["table"])
    queries, width, size, _ = matrices.shape
    if width != n + 1 or size != 1 << n or queries == 0:
        raise ValueError("invalid certificate shape")
    signs = [np.ones((size, size))]
    for bit in range(n):
        phase = 1 - 2 * np.array([(x >> bit) & 1 for x in range(size)])
        signs.append(np.outer(phase, phase))
    residuals = [np.max(np.abs(sum(matrices[0]) - 1))]
    for step in range(1, queries):
        residuals.append(np.max(np.abs(sum(matrices[step]) - sum(
            signs[bit] * matrices[step - 1, bit] for bit in range(n + 1)
        ))))
    final = sum(signs[bit] * matrices[-1, bit] for bit in range(n + 1))
    values = [(table >> x) & 1 for x in range(size)]
    different = np.not_equal.outer(values, values)
    if np.any(different):
        residuals.append(np.max(np.abs(final[different])))
    residuals.extend(max(0.0, -np.linalg.eigvalsh(matrix)[0])
                     for row in matrices for matrix in row)
    return float(max(residuals))
