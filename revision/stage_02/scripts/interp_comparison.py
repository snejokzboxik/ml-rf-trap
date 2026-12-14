"""Experiment D: P1 vertex-averaged vs P2 quadratic FEM vs local polynomial reconstruction."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.tri import Triangulation
from numpy.typing import NDArray
from scipy.ndimage import minimum_filter
from scipy.optimize import minimize, root
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import splu
from skfem import Basis, ElementTriP1, ElementTriP2, asm
from skfem.models.poisson import laplace

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from checkpoint_db import CheckpointDB  # noqa: E402
from fem_core import (  # noqa: E402
    FastRecoveredField,
    build_stage2_forward_config,
    generate_stage2_mesh,
    match_minima_optimal,
    prepare_reusable_system,
    run_robust_minima_fast,
)
from rf_trap_forward.dataset import sort_points_by_polar_angle  # noqa: E402
from rf_trap_forward.field import recover_nodal_electric_field  # noqa: E402
from rf_trap_forward.geometry import TrapGeometry, build_geometry_from_absolute_displacements  # noqa: E402
from rf_trap_forward.mesh import TrapMesh  # noqa: E402
from rf_trap_forward.minima_modes import RobustMinimaConfig  # noqa: E402


STAGE2_DIR = Path(__file__).resolve().parent.parent


class P2RecoveredField:
    """Direct piecewise-linear electric field E = -grad(phi_P2) from P2 quadratic FEM."""

    def __init__(
        self,
        geometry: TrapGeometry,
        trap_mesh: TrapMesh,
        basis_p2: Basis,
        potential_p2: NDArray[np.float64],
    ) -> None:
        self.geometry = geometry
        self.mesh = trap_mesh.mesh
        self.basis_p2 = basis_p2
        self.potential_p2 = np.asarray(potential_p2, dtype=float)
        self._tri = Triangulation(self.mesh.p[0], self.mesh.p[1], self.mesh.t.T)
        self._trifinder = self._tri.get_trifinder()

        # Precompute affine inverse Jacobians for every triangle:
        # [x - x0, y - y0]^T = J [L1, L2]^T, J = [[x1-x0, x2-x0], [y1-y0, y2-y0]]
        pts = self.mesh.p
        tris = self.mesh.t
        p0 = pts[:, tris[0]]
        p1 = pts[:, tris[1]]
        p2 = pts[:, tris[2]]
        self.p0 = p0  # (2, n_tri)
        dx1 = p1[0] - p0[0]
        dy1 = p1[1] - p0[1]
        dx2 = p2[0] - p0[0]
        dy2 = p2[1] - p0[1]
        det = dx1 * dy2 - dx2 * dy1
        # inv(J) columns: dL1/dx, dL1/dy; dL2/dx, dL2/dy -> store J_inv shape (2, 2, n_tri)
        # J_inv = (1/det) * [[dy2, -dx2], [-dy1, dx1]]
        self.j_inv_00 = dy2 / det
        self.j_inv_01 = -dx2 / det
        self.j_inv_10 = -dy1 / det
        self.j_inv_11 = dx1 / det
        self.edofs = basis_p2.element_dofs  # (6, n_tri)

    def evaluate_efield(self, points_m: NDArray[np.float64]) -> NDArray[np.float64]:
        pts = np.asarray(points_m, dtype=float)
        single = pts.ndim == 1
        if single:
            pts = pts[np.newaxis, :]
        t_idx = np.asarray(self._trifinder(pts[:, 0], pts[:, 1]), dtype=np.int64)
        valid = t_idx >= 0
        out = np.full((pts.shape[0], 2), np.nan, dtype=float)
        if not np.any(valid):
            return out[0] if single else out

        tv = t_idx[valid]
        pv = pts[valid]
        dx = pv[:, 0] - self.p0[0, tv]
        dy = pv[:, 1] - self.p0[1, tv]
        L1 = self.j_inv_00[tv] * dx + self.j_inv_01[tv] * dy
        L2 = self.j_inv_10[tv] * dx + self.j_inv_11[tv] * dy
        L0 = 1.0 - L1 - L2

        # Derivatives of 6 P2 basis functions w.r.t. (L1, L2), using dL0/dL1 = -1, dL0/dL2 = -1:
        # psi0 = L0*(2*L0-1), dpsi0/dL0 = 4*L0 - 1
        d0 = -(4.0 * L0 - 1.0)
        dpsi_dL1 = np.vstack(
            [
                d0,
                4.0 * L1 - 1.0,
                np.zeros_like(L1),
                4.0 * (L0 - L1),
                4.0 * L2,
                -4.0 * L2,
            ]
        )  # (6, n_pts)
        dpsi_dL2 = np.vstack(
            [
                d0,
                np.zeros_like(L2),
                4.0 * L2 - 1.0,
                -4.0 * L1,
                4.0 * L1,
                4.0 * (L0 - L2),
            ]
        )  # (6, n_pts)

        u_loc = self.potential_p2[self.edofs[:, tv]]  # (6, n_pts)
        dphi_dL1 = np.sum(u_loc * dpsi_dL1, axis=0)
        dphi_dL2 = np.sum(u_loc * dpsi_dL2, axis=0)

        # Chain rule: grad_xy(phi) = J^{-T} [dphi/dL1, dphi/dL2]^T
        dphi_dx = self.j_inv_00[tv] * dphi_dL1 + self.j_inv_10[tv] * dphi_dL2
        dphi_dy = self.j_inv_01[tv] * dphi_dL1 + self.j_inv_11[tv] * dphi_dL2
        out[valid, 0] = -dphi_dx
        out[valid, 1] = -dphi_dy
        return out[0] if single else out

    def pseudopotential(self, points_m: NDArray[np.float64]) -> NDArray[np.float64] | float:
        e = self.evaluate_efield(points_m)
        if e.ndim == 1:
            return float(np.dot(e, e))
        return np.einsum("ij,ij->i", e, e)


def solve_p2_on_trap_mesh(
    geometry: TrapGeometry,
    trap_mesh: TrapMesh,
    relative_residual_tol: float = 1.0e-10,
) -> tuple[Basis, NDArray[np.float64], float]:
    """Solve Laplace on the exact same triangular mesh using P2 quadratic elements."""
    mesh = trap_mesh.mesh
    basis_p2 = Basis(mesh, ElementTriP2())
    stiffness = csr_matrix(asm(laplace, basis_p2))

    b_facets = mesh.boundary_facets()
    f_verts = mesh.facets[:, b_facets]  # (2, n_bfacets)

    outer_set = set(int(n) for n in trap_mesh.outer_boundary_nodes)
    outer_mask = np.array(
        [int(f_verts[0, j]) in outer_set and int(f_verts[1, j]) in outer_set for j in range(b_facets.size)],
        dtype=bool,
    )
    outer_dofs = basis_p2.get_dofs(facets=b_facets[outer_mask]).all()

    prescribed = np.zeros(basis_p2.N, dtype=float)
    prescribed[outer_dofs] = geometry.config.outer_potential_v

    dirichlet_parts = [outer_dofs]
    for e_nodes, e_pot in zip(
        trap_mesh.electrode_boundary_nodes_by_electrode,
        geometry.config.resolved_electrode_potentials_v,
        strict=True,
    ):
        e_set = set(int(n) for n in e_nodes)
        e_mask = np.array(
            [int(f_verts[0, j]) in e_set and int(f_verts[1, j]) in e_set for j in range(b_facets.size)],
            dtype=bool,
        )
        e_dofs = basis_p2.get_dofs(facets=b_facets[e_mask]).all()
        prescribed[e_dofs] = e_pot
        dirichlet_parts.append(e_dofs)

    dirichlet_dofs = np.unique(np.concatenate(dirichlet_parts))
    free_dofs = np.setdiff1d(np.arange(basis_p2.N, dtype=np.int64), dirichlet_dofs)

    k_ff = stiffness[free_dofs][:, free_dofs].tocsc()
    k_fd = stiffness[free_dofs][:, dirichlet_dofs].tocsr()
    u_d = prescribed[dirichlet_dofs]
    rhs = -(k_fd @ u_d)
    lu = splu(k_ff)
    u_f = lu.solve(rhs)

    pot = prescribed.copy()
    pot[free_dofs] = u_f
    res = stiffness @ pot
    rel_res = float(np.linalg.norm(res[free_dofs]) / max(float(np.linalg.norm(rhs)), np.finfo(float).tiny))
    if rel_res > relative_residual_tol:
        raise RuntimeError(f"P2 relative residual {rel_res:.3e} exceeded tolerance")
    return basis_p2, pot, rel_res


def find_p2_minima(p2_field: P2RecoveredField, extent_m: float = 8.0e-3) -> NDArray[np.float64]:
    """Coarse-to-fine search on direct P2 effective potential |E_P2|^2."""
    coords = np.linspace(-extent_m, extent_m, 81)
    gx, gy = np.meshgrid(coords, coords, indexing="xy")
    pts = np.column_stack((gx.ravel(), gy.ravel()))
    valid = p2_field.geometry.contains_points(pts)
    vals = np.full(pts.shape[0], np.inf, dtype=float)
    if np.any(valid):
        vals[valid] = p2_field.pseudopotential(pts[valid])
    grid = vals.reshape(gx.shape)
    filt = minimum_filter(grid, size=3, mode="constant", cval=np.inf)
    mask = np.isfinite(grid) & (grid <= filt)
    idx = np.flatnonzero(mask.ravel())
    order = np.argsort(grid.ravel()[idx], kind="stable")[:24]
    seeds = pts[idx[order]]

    refined = []
    for s in seeds:
        init_v = max(float(p2_field.pseudopotential(s)), 1.0)
        if not np.isfinite(init_v):
            continue

        def obj(scaled: NDArray[np.float64]) -> float:
            p = np.asarray(scaled, dtype=float) * extent_m
            if not bool(p2_field.geometry.contains_points(p)[0]):
                return 1.0e20
            v = float(p2_field.pseudopotential(p))
            return v / init_v if np.isfinite(v) else 1.0e20

        res = minimize(
            obj,
            s / extent_m,
            method="L-BFGS-B",
            bounds=((-1.0, 1.0), (-1.0, 1.0)),
            options={"eps": 1.0e-6 / extent_m, "ftol": 1.0e-13, "maxiter": 300},
        )
        pt = np.asarray(res.x, dtype=float) * extent_m
        v_end = float(p2_field.pseudopotential(pt))
        if np.isfinite(v_end):
            refined.append((pt, v_end))

    # Merge within 0.05 mm
    unique: list[tuple[NDArray[np.float64], float]] = []
    for cand in sorted(refined, key=lambda x: x[1]):
        if all(np.linalg.norm(cand[0] - k[0]) > 5.0e-5 for k in unique):
            unique.append(cand)

    # Validate Hessian positive definiteness
    validated = []
    step = 1.0e-5
    for pt, v_end in unique:
        x, y = float(pt[0]), float(pt[1])
        st = np.array([[x, y], [x + step, y], [x - step, y], [x, y + step], [x, y - step],
                       [x + step, y + step], [x + step, y - step], [x - step, y + step], [x - step, y - step]])
        vs = p2_field.pseudopotential(st)
        if not np.all(np.isfinite(vs)):
            continue
        c, xp, xm, yp, ym, pp, pm, mp, mm = vs
        dxx = (xp - 2 * c + xm) / step**2
        dyy = (yp - 2 * c + ym) / step**2
        dxy = (pp - pm - mp + mm) / (4 * step**2)
        eigs = np.linalg.eigvalsh(np.array([[dxx, dxy], [dxy, dyy]]))
        if np.all(eigs > 0.0):
            validated.append((pt, v_end))
    selected = sorted(validated, key=lambda x: x[1])[:3]
    if not selected:
        return np.empty((0, 2), dtype=float)
    return sort_points_by_polar_angle(np.vstack([s[0] for s in selected]))


def local_poly_refine_minima(
    mesh_points_m: NDArray[np.float64],
    potential_v: NDArray[np.float64],
    seed_minima_m: NDArray[np.float64],
    h_mm: float,
) -> tuple[NDArray[np.float64], bool]:
    """Fit local degree-3 polynomial to P1 nodal potential around each seed minimum and find grad(p)=0."""
    pts = mesh_points_m.T  # (N, 2)
    base_r = max(5.0 * h_mm * 1.0e-3, 0.35e-3)
    refined = []
    all_ok = True
    for p0 in seed_minima_m:
        r = base_r
        for _ in range(3):
            dists = np.linalg.norm(pts - p0, axis=1)
            mask = dists <= r
            if int(np.count_nonzero(mask)) >= 30:
                break
            r *= 1.5
        if int(np.count_nonzero(mask)) < 15:
            all_ok = False
            refined.append(p0.copy())
            continue
        loc = (pts[mask] - p0) / r  # scaled to [-1, 1]
        u = loc[:, 0]
        v = loc[:, 1]
        phi_raw = potential_v[mask]
        phi_scaled = (phi_raw - np.mean(phi_raw)) / max(float(np.ptp(phi_raw)), 1.0e-12)
        w = (1.0 - np.clip(dists[mask] / (r * 1.01), 0.0, 1.0) ** 3) ** 3
        sw = np.sqrt(w)
        # Degree-3 monomials: 1, u, v, u^2, uv, v^2, u^3, u^2 v, u v^2, v^3
        X = np.column_stack([np.ones_like(u), u, v, u**2, u * v, v**2, u**3, (u**2) * v, u * (v**2), v**3])
        c, _, _, _ = np.linalg.lstsq(X * sw[:, None], phi_scaled * sw, rcond=None)

        def grad_fn(uv: NDArray[np.float64]) -> NDArray[np.float64]:
            uu, vv = float(uv[0]), float(uv[1])
            gx = c[1] + 2 * c[3] * uu + c[4] * vv + 3 * c[6] * uu**2 + 2 * c[7] * uu * vv + c[8] * vv**2
            gy = c[2] + c[4] * uu + 2 * c[5] * vv + c[7] * uu**2 + 2 * c[8] * uu * vv + 3 * c[9] * vv**2
            return np.asarray([gx, gy], dtype=float)

        res = root(grad_fn, np.zeros(2), method="hybr")
        if res.success and np.max(np.abs(res.x)) <= 0.8:
            p_new = p0 + res.x * r
        else:
            p_new = p0.copy()
            all_ok = False
        refined.append(p_new)
    return sort_points_by_polar_angle(np.vstack(refined)), all_ok


def evaluate_one_interp_case(fem_m: list[list[float]], h_mm: float) -> dict[str, Any]:
    """Run P1 vertex-averaged, P2 quadratic FEM, and local poly on the same mesh."""
    cfg = build_stage2_forward_config(central_mesh_size_mm=h_mm)
    geom = build_geometry_from_absolute_displacements(cfg.geometry, np.asarray(fem_m, dtype=float))
    t0 = time.perf_counter()
    tmesh = generate_stage2_mesh(geom, cfg.mesh, keep_gmsh_alive=True)
    t_mesh = time.perf_counter() - t0

    # 1. P1 reference
    t_p1_0 = time.perf_counter()
    sys_p1 = prepare_reusable_system(tmesh, solver_mode="direct_splu")
    pot_p1, rel_res_p1, _, t_sol_p1 = sys_p1.solve_for_potentials(
        cfg.geometry.resolved_electrode_potentials_v, cfg.geometry.outer_potential_v, cfg.solver
    )
    nodal_e = recover_nodal_electric_field(tmesh.mesh, pot_p1)
    rec_p1 = FastRecoveredField(geom, tmesh.mesh, nodal_e)
    res_p1 = run_robust_minima_fast(rec_p1, pot_p1, cfg.minima, RobustMinimaConfig())
    p1_pts = sort_points_by_polar_angle(np.vstack([m.position_m for m in res_p1.minima])) if res_p1.minima else np.empty((0, 2))
    t_p1 = time.perf_counter() - t_p1_0

    # 2. Local degree-3 polynomial on P1 nodal potential
    t_poly_0 = time.perf_counter()
    if p1_pts.shape == (3, 2):
        poly_pts, poly_ok = local_poly_refine_minima(tmesh.mesh.p, pot_p1, p1_pts, h_mm)
    else:
        poly_pts, poly_ok = np.empty((0, 2)), False
    t_poly = time.perf_counter() - t_poly_0

    # 3. P2 quadratic FEM on the same mesh
    t_p2_0 = time.perf_counter()
    basis_p2, pot_p2, rel_res_p2 = solve_p2_on_trap_mesh(geom, tmesh)
    p2_field = P2RecoveredField(geom, tmesh, basis_p2, pot_p2)
    p2_pts = find_p2_minima(p2_field, extent_m=cfg.minima.search_half_extent_m)
    t_p2 = time.perf_counter() - t_p2_0

    out: dict[str, Any] = {
        "h_mm": h_mm,
        "p1_nodes": tmesh.number_of_nodes,
        "p2_dofs": int(basis_p2.N),
        "triangles": tmesh.number_of_triangles,
        "t_mesh_s": round(t_mesh, 4),
        "p1_time_s": round(t_p1, 4),
        "poly_time_s": round(t_poly, 4),
        "p2_time_s": round(t_p2, 4),
        "p1_rel_res": rel_res_p1,
        "p2_rel_res": rel_res_p2,
        "p1_count": int(res_p1.accepted_candidates),
        "p2_count": int(p2_pts.shape[0]),
        "poly_ok": bool(poly_ok),
        "p1_minima_m": p1_pts.tolist(),
        "p2_minima_m": p2_pts.tolist(),
        "poly_minima_m": poly_pts.tolist(),
    }
    if p1_pts.shape == (3, 2) and p2_pts.shape == (3, 2):
        out["p1_vs_p2"] = match_minima_optimal(p1_pts, p2_pts)
    if p1_pts.shape == (3, 2) and poly_pts.shape == (3, 2):
        out["p1_vs_poly"] = match_minima_optimal(p1_pts, poly_pts)
    if p2_pts.shape == (3, 2) and poly_pts.shape == (3, 2):
        out["p2_vs_poly"] = match_minima_optimal(p2_pts, poly_pts)
    return out


def _interp_worker(t: dict[str, Any]) -> tuple[str, dict[str, Any], float]:
    t0 = time.perf_counter()
    res = evaluate_one_interp_case(t["payload"]["fem_displacements_m"], float(t["mesh_mm"]))
    res["stratum"] = t["payload"]["stratum"]
    return t["task_key"], res, time.perf_counter() - t0


def main() -> int:
    import concurrent.futures
    import multiprocessing as mp
    from worker import init_worker

    parser = argparse.ArgumentParser(description="Experiment D: Gradient interpolation & P2 FEM comparison")
    parser.add_argument("--db", type=Path, default=STAGE2_DIR / "checkpoints" / "stage02.sqlite")
    parser.add_argument("--out-dir", type=Path, default=STAGE2_DIR / "results" / "interpolation_comparison")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--reset", action="store_true")
    args = parser.parse_args()

    df25 = pd.read_csv(STAGE2_DIR / "configs" / "exp_d_selected_25.csv")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    with CheckpointDB(args.db) as db:
        if args.reset:
            with db.conn:
                db.conn.execute("DELETE FROM tasks WHERE experiment_id = 'exp_d_interp';")
        tasks = []
        for _, r in df25.iterrows():
            sid = int(r["sample_id"])
            fem = [[float(r[f"f{k}_dx_m"]), float(r[f"f{k}_dy_m"])] for k in range(1, 5)]
            for h_mm in [0.100, 0.050]:
                tasks.append(
                    {
                        "experiment_id": "exp_d_interp",
                        "config_id": sid,
                        "mesh_mm": h_mm,
                        "drive_mode": "p1_p2_poly",
                        "payload": {"fem_displacements_m": fem, "stratum": str(r["stratum"])},
                    }
                )
        db.register_tasks(tasks)
        db.recover_interrupted("exp_d_interp")
        pending = db.fetch_pending("exp_d_interp")
        print(f"Exp D pending tasks: {len(pending)} (workers={args.workers})", flush=True)
        if pending:
            ctx = mp.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=args.workers, mp_context=ctx, initializer=init_worker
            ) as pool:
                fmap = {}
                for t in pending:
                    db.mark_running(t["task_key"])
                    fmap[pool.submit(_interp_worker, t)] = t
                for i, fut in enumerate(concurrent.futures.as_completed(fmap), start=1):
                    t = fmap[fut]
                    try:
                        tkey, res, dt = fut.result()
                        db.save_completed(tkey, res, dt)
                        print(
                            f"[{i}/{len(pending)}] cfg={t['config_id']} h={t['mesh_mm']} "
                            f"p1_vs_p2={res.get('p1_vs_p2', {}).get('mean_um', float('nan')):.3f}um "
                            f"p1_vs_poly={res.get('p1_vs_poly', {}).get('mean_um', float('nan')):.3f}um "
                            f"({dt:.2f}s)",
                            flush=True,
                        )
                    except Exception as exc:
                        db.save_failed(t["task_key"], type(exc).__name__, str(exc), permanent=True)
                        print(f"[{i}/{len(pending)}] FAILED cfg={t['config_id']}: {exc}", flush=True)

        # Export CSV
        completed = db.get_completed_results("exp_d_interp")
        rows = []
        for c in completed:
            r = c["result"]
            rows.append(
                {
                    "sample_id": int(c["config_id"]),
                    "stratum": r.get("stratum", ""),
                    "h_mm": float(c["mesh_mm"]),
                    "p1_nodes": r["p1_nodes"],
                    "p2_dofs": r["p2_dofs"],
                    "triangles": r["triangles"],
                    "p1_time_s": r["p1_time_s"],
                    "poly_time_s": r["poly_time_s"],
                    "p2_time_s": r["p2_time_s"],
                    "p1_count": r["p1_count"],
                    "p2_count": r["p2_count"],
                    "poly_ok": r["poly_ok"],
                    "p1_vs_p2_mean_um": r.get("p1_vs_p2", {}).get("mean_um"),
                    "p1_vs_p2_max_um": r.get("p1_vs_p2", {}).get("max_um"),
                    "p1_vs_poly_mean_um": r.get("p1_vs_poly", {}).get("mean_um"),
                    "p1_vs_poly_max_um": r.get("p1_vs_poly", {}).get("max_um"),
                    "p2_vs_poly_mean_um": r.get("p2_vs_poly", {}).get("mean_um"),
                    "p1_minima_m": json.dumps(r["p1_minima_m"]),
                    "p2_minima_m": json.dumps(r["p2_minima_m"]),
                    "poly_minima_m": json.dumps(r["poly_minima_m"]),
                }
            )
        pd.DataFrame(rows).to_csv(args.out_dir / "interp_comparison_results.csv", index=False)
    print("Exp D export saved.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
