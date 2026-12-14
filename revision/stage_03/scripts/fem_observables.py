"""Stage 3 FEM observable extractor fixing polar-angle ordering for in-phase Hessians."""

from __future__ import annotations

import gc
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

STAGE3_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STAGE3_DIR.parent.parent
STAGE2_SCRIPTS = REPO_ROOT / "revision" / "stage_02" / "scripts"
if str(STAGE2_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(STAGE2_SCRIPTS))

from fem_core import (  # noqa: E402
    FastRecoveredField,
    _fast_finite_difference_hessian,
    build_stage2_forward_config,
    current_rss_mb,
    generate_stage2_mesh,
    prepare_reusable_system,
    run_robust_minima_fast,
)
from rf_trap_forward.field import recover_nodal_electric_field  # noqa: E402
from rf_trap_forward.geometry import TrapGeometry, build_geometry_from_absolute_displacements  # noqa: E402
from rf_trap_forward.minima_modes import RobustMinimaConfig  # noqa: E402
from rf_trap_forward.real_scale import DIAGONAL_ALTERNATING_POTENTIALS_V  # noqa: E402
from rf_trap_forward.synthetic_dataset import (  # noqa: E402
    DEFAULT_AMBIGUOUS_MINIMUM_DISTANCE_M,
    minimum_pairwise_distance_m,
)


def evaluate_stage3_observables(
    fem_displacements_m: ArrayLike,
    *,
    central_mesh_size_mm: float = 0.10,
    electrode_boundary_mesh_size_mm: float = 0.10,
    outer_mesh_size_mm: float = 2.0,
    solver_mode: str = "direct_splu",
    ambiguity_threshold_m: float = DEFAULT_AMBIGUOUS_MINIMUM_DISTANCE_M,
    keep_gmsh_alive: bool = True,
) -> dict[str, Any]:
    """Solve in-phase and opposite-phase BVP with LU reuse and polar-aligned Hessians.

    Important Stage 3 fix: Stage 2's fem_core sorted in-phase minimum coordinates
    without reordering res.minima before reading psi/hessians. Here we sort res.minima
    explicitly by atan2(y, x) mod 2pi so every (x, y, psi, hessian, eig1, eig2) tuple
    strictly corresponds to the same polar-sorted minimum.
    """
    t0 = time.perf_counter()
    fem_arr = np.asarray(fem_displacements_m, dtype=float).reshape(4, 2)
    cfg_in = build_stage2_forward_config(
        central_mesh_size_mm=central_mesh_size_mm,
        electrode_boundary_mesh_size_mm=electrode_boundary_mesh_size_mm,
        outer_mesh_size_mm=outer_mesh_size_mm,
        electrode_potentials_v=None,
        expected_minima=3,
    )
    robust_cfg = RobustMinimaConfig()

    try:
        geometry = build_geometry_from_absolute_displacements(cfg_in.geometry, fem_arr)
    except ValueError as err:
        return {
            "ok": False,
            "solver_status": "geometry_invalid",
            "in_phase_status": "geometry_overlap",
            "opp_phase_status": "geometry_overlap",
            "rejection_reason": str(err),
            "node_count": 0,
            "triangle_count": 0,
            "t_total_s": time.perf_counter() - t0,
            "peak_rss_mb": current_rss_mb(),
        }

    t_m0 = time.perf_counter()
    try:
        trap_mesh = generate_stage2_mesh(geometry, cfg_in.mesh, keep_gmsh_alive=keep_gmsh_alive)
    except Exception as err:
        return {
            "ok": False,
            "solver_status": "mesh_failed",
            "in_phase_status": "solver_failed",
            "opp_phase_status": "solver_failed",
            "rejection_reason": f"mesh_failed: {err}",
            "node_count": 0,
            "triangle_count": 0,
            "t_mesh_s": time.perf_counter() - t_m0,
            "t_total_s": time.perf_counter() - t0,
            "peak_rss_mb": current_rss_mb(),
        }
    t_mesh_s = time.perf_counter() - t_m0

    try:
        sys_lin = prepare_reusable_system(trap_mesh, solver_mode=solver_mode)
    except Exception as err:
        return {
            "ok": False,
            "solver_status": "assembly_or_factor_failed",
            "in_phase_status": "solver_failed",
            "opp_phase_status": "solver_failed",
            "rejection_reason": f"assembly_or_factor_failed: {err}",
            "node_count": trap_mesh.number_of_nodes,
            "triangle_count": trap_mesh.number_of_triangles,
            "t_mesh_s": t_mesh_s,
            "t_total_s": time.perf_counter() - t0,
            "peak_rss_mb": current_rss_mb(),
        }

    out: dict[str, Any] = {
        "ok": True,
        "solver_status": "solved",
        "solver_method": sys_lin.solver_method,
        "node_count": int(trap_mesh.number_of_nodes),
        "triangle_count": int(trap_mesh.number_of_triangles),
        "t_mesh_s": float(t_mesh_s),
        "t_assemble_s": float(sys_lin.t_assemble_s),
        "t_factor_s": float(sys_lin.t_factor_s),
        "t_in_solve_s": 0.0,
        "t_in_minima_s": 0.0,
        "t_opp_solve_s": 0.0,
        "t_opp_minima_s": 0.0,
    }

    # --- 1. In-phase driving (+1, +1, +1, +1 V) ---
    try:
        pot_in, rel_res_in, b_err_in, t_sol_in = sys_lin.solve_for_potentials(
            cfg_in.geometry.resolved_electrode_potentials_v,
            cfg_in.geometry.outer_potential_v,
            cfg_in.solver,
        )
        t_min0 = time.perf_counter()
        nodal_e_in = recover_nodal_electric_field(trap_mesh.mesh, pot_in)
        rec_in = FastRecoveredField(geometry, trap_mesh.mesh, nodal_e_in)
        res_in = run_robust_minima_fast(rec_in, pot_in, cfg_in.minima, robust_cfg)

        if res_in.minima:
            raw_pos = np.vstack([m.position_m for m in res_in.minima])
            angles = np.mod(np.arctan2(raw_pos[:, 1], raw_pos[:, 0]), 2.0 * np.pi)
            order = np.argsort(angles, kind="stable")
            sorted_minima = [res_in.minima[int(i)] for i in order]
            positions = raw_pos[order]
        else:
            sorted_minima = []
            positions = np.empty((0, 2), dtype=float)

        n_det_in = int(res_in.accepted_candidates)
        pairwise = minimum_pairwise_distance_m(positions) if positions.shape[0] >= 2 else float("nan")
        if n_det_in < 3:
            in_status = "fewer_than_three_minima"
            in_rej = f"accepted_candidates={n_det_in}"
        elif n_det_in > 3:
            in_status = "more_than_three_minima"
            in_rej = f"accepted_candidates={n_det_in}"
        elif positions.shape != (3, 2):
            in_status = "not_three_minima"
            in_rej = f"positions_shape={positions.shape}"
        elif pairwise < ambiguity_threshold_m:
            in_status = "ambiguous_branch"
            in_rej = f"min_pairwise_distance_m={pairwise:.6e}"
        else:
            in_status = "accepted"
            in_rej = ""

        in_hess_mats: list[list[float] | None] = []
        in_eigs: list[list[float] | None] = []
        in_psis: list[float] = []
        all_in_hess_valid = len(sorted_minima) == 3
        for m in sorted_minima:
            in_psis.append(float(m.pseudopotential_v2_per_m2))
            h_mat = _fast_finite_difference_hessian(rec_in, m.position_m, cfg_in.minima.hessian_step_m)
            if h_mat is None or not np.all(np.isfinite(h_mat)):
                all_in_hess_valid = False
                in_hess_mats.append(None)
                in_eigs.append(None)
            else:
                ev = np.sort(np.linalg.eigvalsh(h_mat))
                if not np.all(np.isfinite(ev)) or float(ev[0]) <= 0.0:
                    all_in_hess_valid = False
                in_hess_mats.append([float(h_mat[0, 0]), float(h_mat[0, 1]), float(h_mat[1, 1])])
                in_eigs.append([float(ev[0]), float(ev[1])])

        t_min_in = time.perf_counter() - t_min0
        out["t_in_solve_s"] = float(t_sol_in)
        out["t_in_minima_s"] = float(t_min_in)
        out["in_phase"] = {
            "solver_status": "solved",
            "status": in_status,
            "rejection_reason": in_rej,
            "relative_free_residual": float(rel_res_in),
            "boundary_error_v": float(b_err_in),
            "accepted_candidate_count": n_det_in,
            "rejected_candidate_count": int(res_in.rejected_candidates),
            "selected_interpolation_sensitive_count": int(res_in.selected_interpolation_sensitive),
            "minima_m": positions.tolist(),
            "min_pairwise_distance_m": None if not math.isfinite(pairwise) else float(pairwise),
            "psi_values": in_psis,
            "hessian_triples": in_hess_mats,
            "hessian_eigenvalues": in_eigs,
            "valid_hessians": bool(all_in_hess_valid),
            "hessian_step_m": float(cfg_in.minima.hessian_step_m),
        }
    except Exception as err:
        out["ok"] = False
        out["in_phase"] = {
            "solver_status": "failed",
            "status": "solver_failed",
            "rejection_reason": f"{type(err).__name__}: {err}",
            "valid_hessians": False,
        }

    # --- 2. Opposite-phase quadrupole driving (+1, -1, -1, +1 V), reusing LU factorization ---
    cfg_opp = build_stage2_forward_config(
        central_mesh_size_mm=central_mesh_size_mm,
        electrode_boundary_mesh_size_mm=electrode_boundary_mesh_size_mm,
        outer_mesh_size_mm=outer_mesh_size_mm,
        electrode_potentials_v=DIAGONAL_ALTERNATING_POTENTIALS_V,
        expected_minima=1,
    )
    geom_opp = TrapGeometry(
        config=cfg_opp.geometry,
        centers_m=geometry.centers_m,
        displacements_m=geometry.displacements_m,
    )
    try:
        pot_opp, rel_res_opp, b_err_opp, t_sol_opp = sys_lin.solve_for_potentials(
            DIAGONAL_ALTERNATING_POTENTIALS_V,
            cfg_opp.geometry.outer_potential_v,
            cfg_opp.solver,
        )
        t_min0 = time.perf_counter()
        nodal_e_opp = recover_nodal_electric_field(trap_mesh.mesh, pot_opp)
        rec_opp = FastRecoveredField(geom_opp, trap_mesh.mesh, nodal_e_opp)
        res_opp = run_robust_minima_fast(rec_opp, pot_opp, cfg_opp.minima, robust_cfg)

        opp_pos = np.vstack([m.position_m for m in res_opp.minima]) if res_opp.minima else np.empty((0, 2), dtype=float)
        opp_n = int(res_opp.accepted_candidates)
        opp_status = "accepted" if (opp_n == 1 and opp_pos.shape == (1, 2)) else f"opp_candidates_{opp_n}"
        opp_hess_triple = None
        opp_eig = None
        opp_psi = float(res_opp.minima[0].pseudopotential_v2_per_m2) if res_opp.minima else float("nan")
        valid_opp_hess = False
        if opp_status == "accepted":
            h_opp = _fast_finite_difference_hessian(rec_opp, opp_pos[0], cfg_opp.minima.hessian_step_m)
            if h_opp is not None and np.all(np.isfinite(h_opp)):
                ev_opp = np.sort(np.linalg.eigvalsh(h_opp))
                if np.all(np.isfinite(ev_opp)) and float(ev_opp[0]) > 0.0:
                    valid_opp_hess = True
                opp_hess_triple = [float(h_opp[0, 0]), float(h_opp[0, 1]), float(h_opp[1, 1])]
                opp_eig = [float(ev_opp[0]), float(ev_opp[1])]

        t_min_opp = time.perf_counter() - t_min0
        out["t_opp_solve_s"] = float(t_sol_opp)
        out["t_opp_minima_s"] = float(t_min_opp)
        out["opposite_phase"] = {
            "solver_status": "solved",
            "status": opp_status,
            "rejection_reason": "" if opp_status == "accepted" else opp_status,
            "relative_free_residual": float(rel_res_opp),
            "boundary_error_v": float(b_err_opp),
            "accepted_candidate_count": opp_n,
            "rejected_candidate_count": int(res_opp.rejected_candidates),
            "selected_interpolation_sensitive_count": int(res_opp.selected_interpolation_sensitive),
            "minima_m": opp_pos.tolist(),
            "psi_value": None if not math.isfinite(opp_psi) else opp_psi,
            "hessian_triple": opp_hess_triple,
            "hessian_eigenvalues": opp_eig,
            "valid_hessian": bool(valid_opp_hess),
            "hessian_step_m": float(cfg_opp.minima.hessian_step_m),
        }
    except Exception as err:
        out["opposite_phase"] = {
            "solver_status": "failed",
            "status": "solver_failed",
            "rejection_reason": f"{type(err).__name__}: {err}",
            "valid_hessian": False,
        }

    del sys_lin, trap_mesh
    if out["node_count"] > 80_000:
        gc.collect()
    out["t_total_s"] = float(time.perf_counter() - t0)
    out["peak_rss_mb"] = current_rss_mb()
    return out
