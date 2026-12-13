"""Diagnose the physical/numerical origin of the ~3-4 um residual discrepancy between refined meshes."""

from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
import sys
from pathlib import Path
from typing import Any

import gmsh
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from skfem import MeshTri

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from fem_core import (  # noqa: E402
    FastRecoveredField,
    build_stage2_forward_config,
    generate_stage2_mesh,
    match_minima_optimal,
    prepare_reusable_system,
    run_robust_minima_fast,
)
from interp_comparison import P2RecoveredField, find_p2_minima, solve_p2_on_trap_mesh  # noqa: E402
from rf_trap_forward.config import MeshConfig, MeshSizeFieldConfig, MinimaSearchConfig  # noqa: E402
from rf_trap_forward.dataset import sort_points_by_polar_angle  # noqa: E402
from rf_trap_forward.field import recover_nodal_electric_field  # noqa: E402
from rf_trap_forward.geometry import build_geometry_from_absolute_displacements  # noqa: E402
from rf_trap_forward.minima_modes import RobustMinimaConfig  # noqa: E402


STAGE2_DIR = Path(__file__).resolve().parent.parent


def _run_p1_with_custom_mesh(
    fem: np.ndarray,
    *,
    central_mm: float,
    electrode_mm: float,
    outer_mm: float,
    mesh_size_min_m: float,
    mesh_size_max_m: float,
    gmsh_algorithm: int = 6,
    random_factor: float = 0.0,
    random_seed: int = 1,
    compute_p2: bool = False,
) -> dict[str, Any]:
    cfg = build_stage2_forward_config(
        central_mesh_size_mm=central_mm,
        electrode_boundary_mesh_size_mm=electrode_mm,
        outer_mesh_size_mm=outer_mm,
    )
    mesh_cfg = MeshConfig(
        characteristic_length_m=cfg.mesh.characteristic_length_m,
        boundary_tolerance_m=cfg.mesh.boundary_tolerance_m,
        gmsh_algorithm=gmsh_algorithm,
        random_seed=random_seed,
        random_factor=random_factor,
        reproducible=(random_factor == 0.0),
        size_field=cfg.mesh.size_field,
    )
    geom = build_geometry_from_absolute_displacements(cfg.geometry, fem)
    tmesh = generate_stage2_mesh(
        geom,
        mesh_cfg,
        mesh_size_min_m=mesh_size_min_m,
        mesh_size_max_m=mesh_size_max_m,
        keep_gmsh_alive=True,
    )
    sys_p1 = prepare_reusable_system(tmesh, solver_mode="direct_splu")
    pot, _, _, _ = sys_p1.solve_for_potentials(
        cfg.geometry.resolved_electrode_potentials_v, cfg.geometry.outer_potential_v, cfg.solver
    )
    nodal_e = recover_nodal_electric_field(tmesh.mesh, pot)
    rec = FastRecoveredField(geom, tmesh.mesh, nodal_e)
    res_p1 = run_robust_minima_fast(rec, pot, cfg.minima, RobustMinimaConfig())
    p1_pts = sort_points_by_polar_angle(np.vstack([m.position_m for m in res_p1.minima]))

    out: dict[str, Any] = {
        "nodes": tmesh.number_of_nodes,
        "tris": tmesh.number_of_triangles,
        "p1_pts": p1_pts,
        "geom": geom,
        "tmesh": tmesh,
        "rec": rec,
        "cfg": cfg,
    }
    if compute_p2:
        basis_p2, pot_p2, _ = solve_p2_on_trap_mesh(geom, tmesh)
        p2_field = P2RecoveredField(geom, tmesh, basis_p2, pot_p2)
        p2_pts = find_p2_minima(p2_field, extent_m=cfg.minima.search_half_extent_m)
        out["p2_pts"] = p2_pts
    return out


def _tightened_localization_shift(rec: FastRecoveredField, p1_pts: np.ndarray) -> float:
    """Compare default L-BFGS-B minimum location against tightened L-BFGS-B (step=1e-8 m, ftol=1e-15)."""
    extent = 8.0e-3
    tight_pts = []
    for p0 in p1_pts:
        init_v = max(float(rec.pseudopotential(p0)), 1.0)

        def obj(scaled: np.ndarray) -> float:
            pt = np.asarray(scaled, dtype=float) * extent
            return float(rec.pseudopotential(pt)) / init_v

        r = minimize(
            obj,
            p0 / extent,
            method="L-BFGS-B",
            bounds=((-1.0, 1.0), (-1.0, 1.0)),
            options={"eps": 1.0e-8 / extent, "ftol": 1.0e-15, "gtol": 1.0e-14, "maxiter": 500},
        )
        tight_pts.append(np.asarray(r.x, dtype=float) * extent)
    return float(match_minima_optimal(p1_pts, np.vstack(tight_pts))["mean_um"])


def _exact_cell_zero_shift(rec: FastRecoveredField, p1_pts: np.ndarray) -> float:
    """Compare default L-BFGS-B minimum location against exact analytical E_rec=0 inside containing triangle."""
    mesh = rec.mesh
    nodal = rec.electric_field_nodes_v_per_m
    tris = mesh.t
    t_indices = rec.find_triangles(p1_pts)
    zero_pts = []
    for p0, tidx in zip(p1_pts, t_indices):
        if tidx < 0:
            zero_pts.append(p0)
            continue
        tri = tris[:, int(tidx)]
        vals = nodal[:, tri]
        mat = np.column_stack((vals[:, 1] - vals[:, 0], vals[:, 2] - vals[:, 0]))
        if abs(float(np.linalg.det(mat))) < 1.0e-20:
            zero_pts.append(p0)
            continue
        uv = np.linalg.solve(mat, -vals[:, 0])
        bary = np.array([1.0 - uv.sum(), uv[0], uv[1]])
        if np.min(bary) >= -1e-6 and np.max(bary) <= 1.0 + 1e-6:
            zero_pts.append(mesh.p[:, tri] @ bary)
        else:
            zero_pts.append(p0)
    return float(match_minima_optimal(p1_pts, np.vstack(zero_pts))["mean_um"])


def main() -> int:
    exp_c = pd.read_csv(STAGE2_DIR / "configs" / "exp_c_selected_10.csv")
    exp_a = pd.read_csv(STAGE2_DIR / "configs" / "exp_a_selected_200.csv").set_index("sample_id")
    out_dir = STAGE2_DIR / "results" / "mesh_provenance"
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for _, rc in exp_c.iterrows():
        sid = int(rc["sample_id"])
        crit = str(rc["selection_criterion"])
        r_src = exp_a.loc[sid]
        fem = np.array([[float(r_src[f"f{k}_dx_m"]), float(r_src[f"f{k}_dy_m"])] for k in range(1, 5)])

        # A. Decoupled meshes (as in Exp B/C: electrode fixed at 0.10 mm, MeshSizeMax=1.0 mm)
        d100 = _run_p1_with_custom_mesh(fem, central_mm=0.10, electrode_mm=0.10, outer_mm=2.0, mesh_size_min_m=1.0e-4, mesh_size_max_m=1.0e-3, compute_p2=True)
        d050 = _run_p1_with_custom_mesh(fem, central_mm=0.05, electrode_mm=0.10, outer_mm=2.0, mesh_size_min_m=5.0e-5, mesh_size_max_m=1.0e-3, compute_p2=True)
        d025 = _run_p1_with_custom_mesh(fem, central_mm=0.025, electrode_mm=0.10, outer_mm=2.0, mesh_size_min_m=2.5e-5, mesh_size_max_m=1.0e-3, compute_p2=False)

        # B. Localization error on fixed h=0.050 mm mesh
        loc_tight_050 = _tightened_localization_shift(d050["rec"], d050["p1_pts"])
        loc_cell_050 = _exact_cell_zero_shift(d050["rec"], d050["p1_pts"])

        # C. Remeshing topology/algorithm jitter at fixed h=0.050 mm (Alg 6 Frontal vs Alg 5 Delaunay)
        alg5_050 = _run_p1_with_custom_mesh(fem, central_mm=0.05, electrode_mm=0.10, outer_mm=2.0, mesh_size_min_m=5.0e-5, mesh_size_max_m=1.0e-3, gmsh_algorithm=5, compute_p2=False)
        alg5_025 = _run_p1_with_custom_mesh(fem, central_mm=0.025, electrode_mm=0.10, outer_mm=2.0, mesh_size_min_m=2.5e-5, mesh_size_max_m=1.0e-3, gmsh_algorithm=5, compute_p2=False)

        # D. Coupled global refinement (electrode=central=h, outer=MeshSizeMax=10*h)
        c050 = _run_p1_with_custom_mesh(fem, central_mm=0.05, electrode_mm=0.05, outer_mm=0.50, mesh_size_min_m=2.5e-5, mesh_size_max_m=0.50e-3, compute_p2=True)
        c025 = _run_p1_with_custom_mesh(fem, central_mm=0.025, electrode_mm=0.025, outer_mm=0.25, mesh_size_min_m=1.25e-5, mesh_size_max_m=0.25e-3, compute_p2=False)

        row = {
            "sample_id": sid,
            "selection_criterion": crit,
            "min_sep_mm": float(rc["min_pairwise_distance_mm"]),
            # Decoupled P1 refinement
            "decoupled_p1_100_050_um": match_minima_optimal(d100["p1_pts"], d050["p1_pts"])["mean_um"],
            "decoupled_p1_050_025_um": match_minima_optimal(d050["p1_pts"], d025["p1_pts"])["mean_um"],
            # Coupled global P1 refinement
            "coupled_p1_100_050_um": match_minima_optimal(d100["p1_pts"], c050["p1_pts"])["mean_um"],
            "coupled_p1_050_025_um": match_minima_optimal(c050["p1_pts"], c025["p1_pts"])["mean_um"],
            # P2 quadratic FEM refinement (0.100 -> 0.050)
            "decoupled_p2_100_050_um": match_minima_optimal(d100["p2_pts"], d050["p2_pts"])["mean_um"] if (len(d100["p2_pts"])==3 and len(d050["p2_pts"])==3) else np.nan,
            "coupled_p2_100_050_um": match_minima_optimal(d100["p2_pts"], c050["p2_pts"])["mean_um"] if (len(d100["p2_pts"])==3 and len(c050["p2_pts"])==3) else np.nan,
            "p1_vs_p2_at_050_um": match_minima_optimal(d050["p1_pts"], d050["p2_pts"])["mean_um"] if len(d050["p2_pts"])==3 else np.nan,
            # Fixed-h mesh-algorithm jitter (Alg 6 vs Alg 5)
            "p1_alg6_vs_alg5_at_050_um": match_minima_optimal(d050["p1_pts"], alg5_050["p1_pts"])["mean_um"],
            "p1_alg6_vs_alg5_at_025_um": match_minima_optimal(d025["p1_pts"], alg5_025["p1_pts"])["mean_um"],
            # Localization resolution on fixed 0.050 mesh
            "loc_tight_lbfgs_050_um": loc_tight_050,
            "loc_exact_cell_zero_050_um": loc_cell_050,
        }
        rows.append(row)
        print(
            f"sid={sid} ({crit[:7]}): P1_dec(100->50={row['decoupled_p1_100_050_um']:.2f}, 50->25={row['decoupled_p1_050_025_um']:.2f}) | "
            f"P1_coup(50->25={row['coupled_p1_050_025_um']:.2f}) | P2(100->50={row['decoupled_p2_100_050_um']:.2f}) | "
            f"AlgJitter(50={row['p1_alg6_vs_alg5_at_050_um']:.2f}, 25={row['p1_alg6_vs_alg5_at_025_um']:.2f}) | "
            f"LocTight={loc_tight_050:.4f}um",
            flush=True,
        )

    df_res = pd.DataFrame(rows)
    df_res.to_csv(out_dir / "residual_decomposition.csv", index=False)

    summary = []
    metric_cols = [c for c in df_res.columns if c.endswith("_um")]
    for col in metric_cols:
        v = df_res[col].dropna().to_numpy()
        v_typ = df_res[df_res["selection_criterion"] == "typical_median_discrepancy"][col].dropna().to_numpy()
        summary.append(
            {
                "factor_metric": col,
                "all10_mean_um": float(np.mean(v)) if v.size else np.nan,
                "all10_median_um": float(np.median(v)) if v.size else np.nan,
                "all10_max_um": float(np.max(v)) if v.size else np.nan,
                "typical4_mean_um": float(np.mean(v_typ)) if v_typ.size else np.nan,
                "typical4_median_um": float(np.median(v_typ)) if v_typ.size else np.nan,
            }
        )
    df_sum = pd.DataFrame(summary)
    df_sum.to_csv(STAGE2_DIR / "tables" / "residual_discrepancy_decomposition.csv", index=False)
    print("\nResidual discrepancy decomposition summary:")
    print(df_sum.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
