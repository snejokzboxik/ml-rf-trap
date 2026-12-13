"""Core FEM, meshing, fast vectorized field recovery, and solver reuse for Stage 2."""

from __future__ import annotations

import gc
import math
import time
from dataclasses import dataclass, field
from typing import Any, Sequence
from uuid import uuid4

import gmsh
import numpy as np
from matplotlib.tri import LinearTriInterpolator, Triangulation
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import linear_sum_assignment, minimize
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import cg, splu
from skfem import Basis, ElementTriP1, ElementTriP2, MeshTri, asm
from skfem.models.poisson import laplace

from rf_trap_forward.config import (
    ForwardModelConfig,
    GeometryConfig,
    MeshConfig,
    MinimaSearchConfig,
    SolverConfig,
)
from rf_trap_forward.dataset import sort_points_by_polar_angle
from rf_trap_forward.field import PointOutsideVacuumError, element_electric_fields, recover_nodal_electric_field
from rf_trap_forward.geometry import TrapGeometry, build_geometry_from_absolute_displacements, geometry_sanity
from rf_trap_forward.mesh import (
    GMSH_MESH_SIZE_MAX_M,
    GMSH_MESH_SIZE_MIN_M,
    TrapMesh,
    _configure_mesh_size_fields,
    _index_gmsh_mesh,
    classify_circular_boundary_nodes,
)
from rf_trap_forward.minima import (
    LocalMinimum,
    MinimaDiagnostics,
    RefinedCandidate,
    _detect_candidates,
    _merge_candidates,
)
from rf_trap_forward.minima_modes import (
    CandidateQualityMetrics,
    CandidateSeed,
    MinimaModeResult,
    RobustMinimaConfig,
    classify_facet_sensitive,
    classify_hessian_stability,
    select_robust_candidates,
)
from rf_trap_forward.real_scale import (
    DIAGONAL_ALTERNATING_POTENTIALS_V,
    REAL_CENTRAL_REFINEMENT_RADIUS_M,
    REAL_COARSE_MESH_SIZES_M,
    REAL_ELECTRODE_BOUNDARY_MESH_SIZE_M,
    REAL_SEARCH_HALF_WIDTH_M,
    locally_refined_real_scale_forward_config,
    real_scale_geometry_config,
)
from rf_trap_forward.synthetic_dataset import (
    DEFAULT_AMBIGUOUS_MINIMUM_DISTANCE_M,
    minimum_pairwise_distance_m,
)

try:
    import pyamg
except ImportError:  # pragma: no cover
    pyamg = None

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


def current_rss_mb() -> float:
    """Return current process RSS in MiB if psutil is available."""
    if psutil is None:
        return float("nan")
    return float(psutil.Process().memory_info().rss / (1024.0 * 1024.0))


def build_stage2_forward_config(
    central_mesh_size_mm: float,
    *,
    electrode_boundary_mesh_size_mm: float = 0.10,
    outer_mesh_size_mm: float = 2.0,
    electrode_potentials_v: tuple[float, float, float, float] | None = None,
    expected_minima: int = 3,
) -> ForwardModelConfig:
    """Build ForwardModelConfig preserving original geometry and outer settings."""
    central_m = float(central_mesh_size_mm) * 1.0e-3
    elec_m = float(electrode_boundary_mesh_size_mm) * 1.0e-3
    outer_m = float(outer_mesh_size_mm) * 1.0e-3
    cfg = locally_refined_real_scale_forward_config(
        central_mesh_size_m=central_m,
        outer_mesh_size_m=outer_m,
        electrode_boundary_mesh_size_m=elec_m,
        central_region_radius_m=REAL_CENTRAL_REFINEMENT_RADIUS_M,
        search_half_width_m=REAL_SEARCH_HALF_WIDTH_M,
        electrode_potentials_v=electrode_potentials_v,
    )
    if expected_minima != cfg.minima.expected_minima:
        cfg = ForwardModelConfig(
            geometry=cfg.geometry,
            mesh=cfg.mesh,
            solver=cfg.solver,
            minima=MinimaSearchConfig(
                search_half_extent_m=cfg.minima.search_half_extent_m,
                coarse_grid_points_per_axis=cfg.minima.coarse_grid_points_per_axis,
                candidate_neighborhood=cfg.minima.candidate_neighborhood,
                maximum_candidates=cfg.minima.maximum_candidates,
                optimizer_step_m=cfg.minima.optimizer_step_m,
                optimizer_ftol=cfg.minima.optimizer_ftol,
                optimizer_max_iterations=cfg.minima.optimizer_max_iterations,
                optimizer_max_line_search_steps=cfg.minima.optimizer_max_line_search_steps,
                merge_distance_m=cfg.minima.merge_distance_m,
                hessian_step_m=cfg.minima.hessian_step_m,
                minimum_hessian_eigenvalue_v2_per_m4=cfg.minima.minimum_hessian_eigenvalue_v2_per_m4,
                invalid_objective_v2_per_m2=cfg.minima.invalid_objective_v2_per_m2,
                expected_minima=expected_minima,
            ),
        )
    return cfg


def generate_stage2_mesh(
    geometry: TrapGeometry,
    mesh_config: MeshConfig,
    *,
    mesh_size_min_m: float | None = None,
    mesh_size_max_m: float | None = None,
    keep_gmsh_alive: bool = True,
) -> TrapMesh:
    """Generate a deterministic P1 mesh with persistent-worker Gmsh safety.

    Crucially, for Stage 2 mesh-refinement runs (h < 0.10 mm), Gmsh's global
    ``Mesh.MeshSizeMin`` must be lowered to ``min(1e-4, central, electrode)``
    so refined central elements are not clamped at 0.10 mm, while keeping
    ``Mesh.MeshSizeMax = 1.0e-3`` and all size-field parameters identical to
    ``rf_trap_forward.mesh.generate_perforated_disk_mesh``.
    """
    centers = np.asarray(geometry.centers_m, dtype=float)
    radii = np.full(4, geometry.config.electrode_radius_m, dtype=float)
    outer_radius_m = geometry.config.outer_radius_m

    if mesh_size_min_m is None:
        if mesh_config.size_field is not None:
            size_min = min(
                GMSH_MESH_SIZE_MIN_M,
                mesh_config.size_field.central_mesh_size_m,
                mesh_config.size_field.electrode_boundary_mesh_size_m,
            )
        else:
            size_min = min(GMSH_MESH_SIZE_MIN_M, mesh_config.characteristic_length_m)
    else:
        size_min = float(mesh_size_min_m)

    size_max = float(GMSH_MESH_SIZE_MAX_M if mesh_size_max_m is None else mesh_size_max_m)

    owned_session = not bool(gmsh.isInitialized())
    if owned_session:
        gmsh.initialize(argv=[], readConfigFiles=False)
    model_name = f"stage2_trap_{uuid4().hex}"
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.option.setNumber("Mesh.MaxNumThreads2D", 1)
        gmsh.option.setNumber("Mesh.Algorithm", mesh_config.gmsh_algorithm)
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.Reproducible", float(mesh_config.reproducible))
        gmsh.option.setNumber("Mesh.MeshSizeMin", size_min)
        gmsh.option.setNumber("Mesh.MeshSizeMax", size_max)
        gmsh.option.setNumber("Mesh.RandomFactor", mesh_config.random_factor)
        gmsh.option.setNumber("Mesh.RandomSeed", mesh_config.random_seed)
        gmsh.model.add(model_name)

        outer_tag = gmsh.model.occ.addDisk(0.0, 0.0, 0.0, outer_radius_m, outer_radius_m, tag=1)
        hole_tags = [
            gmsh.model.occ.addDisk(
                float(center[0]),
                float(center[1]),
                0.0,
                float(radius),
                float(radius),
                tag=index + 2,
            )
            for index, (center, radius) in enumerate(zip(centers, radii, strict=True))
        ]
        surfaces, _ = gmsh.model.occ.cut(
            [(2, outer_tag)],
            [(2, tag) for tag in hole_tags],
            removeObject=True,
            removeTool=True,
        )
        gmsh.model.occ.synchronize()
        surface_tags = [tag for dimension, tag in surfaces if dimension == 2]
        if len(surface_tags) != 1:
            raise RuntimeError("Gmsh did not produce one connected vacuum surface")

        if mesh_config.size_field is not None:
            _configure_mesh_size_fields(surface_tags, centers, radii, mesh_config)

        gmsh.model.mesh.generate(2)
        node_tags_raw, coordinates_raw, _ = gmsh.model.mesh.getNodes()
        triangle_type = gmsh.model.mesh.getElementType("triangle", 1)
        _, triangle_node_tags_raw = gmsh.model.mesh.getElementsByType(triangle_type)
        points_m, triangles = _index_gmsh_mesh(
            np.asarray(node_tags_raw, dtype=np.int64),
            np.asarray(coordinates_raw, dtype=float),
            np.asarray(triangle_node_tags_raw, dtype=np.int64),
        )
    finally:
        try:
            if gmsh.isInitialized():
                if keep_gmsh_alive:
                    if gmsh.model.getCurrent() == model_name:
                        gmsh.model.remove()
                else:
                    gmsh.clear()
                    gmsh.finalize()
        except Exception:
            pass

    mesh = MeshTri(points_m.T, triangles.T).oriented()
    outer_nodes, hole_nodes = classify_circular_boundary_nodes(
        mesh,
        outer_radius_m=outer_radius_m,
        hole_centers_m=centers,
        hole_radii_m=radii,
        tolerance_m=mesh_config.boundary_tolerance_m,
    )
    return TrapMesh(
        mesh=mesh,
        outer_boundary_nodes=outer_nodes,
        electrode_boundary_nodes=np.unique(np.concatenate(hole_nodes)),
        electrode_boundary_nodes_by_electrode=hole_nodes,
    )


@dataclass
class FastRecoveredField:
    """Drop-in O(N log N) continuous P1 recovered electric field via matplotlib Triangulation."""

    geometry: TrapGeometry
    mesh: MeshTri
    electric_field_nodes_v_per_m: NDArray[np.float64]
    _tri: Triangulation = field(init=False, repr=False)
    _trifinder: Any = field(init=False, repr=False)
    _interp_ex: LinearTriInterpolator = field(init=False, repr=False)
    _interp_ey: LinearTriInterpolator = field(init=False, repr=False)

    def __post_init__(self) -> None:
        values = np.asarray(self.electric_field_nodes_v_per_m, dtype=float)
        if values.shape != (2, self.mesh.p.shape[1]):
            raise ValueError("electric_field_nodes_v_per_m must have shape (2, n_nodes)")
        if not np.all(np.isfinite(values)):
            raise ValueError("electric_field_nodes_v_per_m must be finite")
        self.electric_field_nodes_v_per_m = values
        self._tri = Triangulation(self.mesh.p[0], self.mesh.p[1], self.mesh.t.T)
        self._trifinder = self._tri.get_trifinder()
        self._interp_ex = LinearTriInterpolator(self._tri, values[0], trifinder=self._trifinder)
        self._interp_ey = LinearTriInterpolator(self._tri, values[1], trifinder=self._trifinder)

    def find_triangles(self, points_m: NDArray[np.float64]) -> NDArray[np.int64]:
        pts = np.asarray(points_m, dtype=float)
        if pts.ndim == 1:
            pts = pts[np.newaxis, :]
        return np.asarray(self._trifinder(pts[:, 0], pts[:, 1]), dtype=np.int64)

    def evaluate(self, points_m: ArrayLike) -> NDArray[np.float64]:
        points = np.asarray(points_m, dtype=float)
        single_point = points.ndim == 1
        if single_point:
            points = points[np.newaxis, :]
        if points.ndim != 2 or points.shape[1] != 2:
            raise ValueError("points_m must have shape (2,) or (n, 2)")
        if not np.all(self.geometry.contains_points(points)):
            raise PointOutsideVacuumError("field points must lie in the vacuum domain")
        ex_ma = self._interp_ex(points[:, 0], points[:, 1])
        ey_ma = self._interp_ey(points[:, 0], points[:, 1])
        if np.any(np.ma.getmaskarray(ex_ma)) or np.any(np.ma.getmaskarray(ey_ma)):
            raise PointOutsideVacuumError("a point lies outside the polygonal FEM approximation")
        out = np.column_stack((np.asarray(ex_ma, dtype=float), np.asarray(ey_ma, dtype=float)))
        return out[0] if single_point else out

    def pseudopotential(self, points_m: ArrayLike) -> NDArray[np.float64] | float:
        field_values = self.evaluate(points_m)
        if field_values.ndim == 1:
            return float(np.dot(field_values, field_values))
        return np.einsum("ij,ij->i", field_values, field_values)


def _vectorized_cell_zero_seeds(
    recovered_field: FastRecoveredField,
    search_config: MinimaSearchConfig,
) -> tuple[CandidateSeed, ...]:
    """Vectorized equivalent of minima_modes._cell_zero_seeds."""
    mesh = recovered_field.mesh
    nodal = recovered_field.electric_field_nodes_v_per_m
    tris = mesh.t
    v0 = nodal[:, tris[0]]
    v1 = nodal[:, tris[1]]
    v2 = nodal[:, tris[2]]
    m0 = v1 - v0
    m1 = v2 - v0
    det = m0[0] * m1[1] - m0[1] * m1[0]
    norm_bound = np.sqrt(m0[0] ** 2 + m0[1] ** 2 + m1[0] ** 2 + m1[1] ** 2)
    scale = np.maximum(norm_bound, 1.0)
    eps = np.finfo(float).eps
    non_singular = np.abs(det) > eps * scale * scale

    # Pre-filter by bounding-box and Cramer's rule
    idx_ns = np.flatnonzero(non_singular)
    if idx_ns.size == 0:
        return ()
    d_ns = det[idx_ns]
    rhs0 = -v0[0, idx_ns]
    rhs1 = -v0[1, idx_ns]
    u = (rhs0 * m1[1, idx_ns] - rhs1 * m1[0, idx_ns]) / d_ns
    v = (m0[0, idx_ns] * rhs1 - m0[1, idx_ns] * rhs0) / d_ns
    w = 1.0 - u - v
    tol = 1.0e-10
    inside_bary = (
        (u >= -tol) & (u <= 1.0 + tol)
        & (v >= -tol) & (v <= 1.0 + tol)
        & (w >= -tol) & (w <= 1.0 + tol)
    )
    cand_tris = idx_ns[inside_bary]
    if cand_tris.size == 0:
        return ()

    # Exact verification on the few candidate triangles (matches original np.linalg.solve)
    seeds: list[CandidateSeed] = []
    for t_idx in cand_tris:
        tri = tris[:, t_idx]
        values = nodal[:, tri]
        matrix = np.column_stack((values[:, 1] - values[:, 0], values[:, 2] - values[:, 0]))
        determinant = float(np.linalg.det(matrix))
        t_scale = max(float(np.linalg.norm(matrix, ord=2)), 1.0)
        if abs(determinant) <= eps * t_scale * t_scale:
            continue
        uv = np.linalg.solve(matrix, -values[:, 0])
        barycentric = np.asarray([1.0 - uv.sum(), uv[0], uv[1]])
        if np.min(barycentric) < -tol or np.max(barycentric) > 1.0 + tol:
            continue
        point = mesh.p[:, tri] @ barycentric
        if np.max(np.abs(point)) > search_config.search_half_extent_m:
            continue
        if not bool(recovered_field.geometry.contains_points(point)[0]):
            continue
        seeds.append(CandidateSeed(point, ("recovered-cell-zero",), 1, True))
    return tuple(seeds)


def _vectorized_raw_element_seeds(
    recovered_field: FastRecoveredField,
    raw_fields: NDArray[np.float64],
    search_config: MinimaSearchConfig,
    limit: int,
) -> tuple[CandidateSeed, ...]:
    """Vectorized equivalent of minima_modes._raw_element_seeds."""
    mesh = recovered_field.mesh
    psi = np.einsum("ij,ij->j", raw_fields, raw_fields)
    n_tris = mesh.t.shape[1]
    f2t = mesh.f2t
    internal = (f2t[0] >= 0) & (f2t[1] >= 0)
    left = f2t[0, internal]
    right = f2t[1, internal]
    has_neighbor = np.zeros(n_tris, dtype=bool)
    has_neighbor[left] = True
    has_neighbor[right] = True

    is_local = np.ones(n_tris, dtype=bool)
    # A triangle fails if any adjacent triangle has strictly lower psi
    bad_left = psi[left] > psi[right]
    bad_right = psi[right] > psi[left]
    np.logical_and.at(is_local, left, ~bad_left)
    np.logical_and.at(is_local, right, ~bad_right)

    centroids = np.mean(mesh.p[:, mesh.t], axis=1).T
    in_box = np.max(np.abs(centroids), axis=1) <= search_config.search_half_extent_m
    valid_indices = np.flatnonzero(has_neighbor & is_local & in_box)
    if valid_indices.size == 0:
        return ()
    # Deterministic tie-breaking by (psi[idx], idx)
    order = np.lexsort((valid_indices, psi[valid_indices]))[:limit]
    chosen = valid_indices[order]
    return tuple(
        CandidateSeed(centroids[int(idx)].copy(), ("raw-element-local-low",), 1, True)
        for idx in chosen
    )


def _fast_coarse_scan(
    recovered_field: FastRecoveredField,
    config: MinimaSearchConfig,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    coordinates = np.linspace(
        -config.search_half_extent_m,
        config.search_half_extent_m,
        config.coarse_grid_points_per_axis,
    )
    grid_x, grid_y = np.meshgrid(coordinates, coordinates, indexing="xy")
    points = np.column_stack((grid_x.ravel(), grid_y.ravel()))
    valid = recovered_field.geometry.contains_points(points)
    values = np.full(points.shape[0], np.inf, dtype=float)
    if np.any(valid):
        values[valid] = np.asarray(recovered_field.pseudopotential(points[valid]))
    return points, values.reshape(grid_x.shape), int(np.count_nonzero(valid))


def _fast_refine_candidate(
    recovered_field: FastRecoveredField,
    start_m: NDArray[np.float64],
    config: MinimaSearchConfig,
) -> RefinedCandidate | None:
    extent = config.search_half_extent_m
    initial_value = float(recovered_field.pseudopotential(start_m))
    objective_scale = max(initial_value, 1.0)

    def scaled_objective(scaled_position: NDArray[np.float64]) -> float:
        point_m = np.asarray(scaled_position, dtype=float) * extent
        if not bool(recovered_field.geometry.contains_points(point_m)[0]):
            return config.invalid_objective_v2_per_m2 / objective_scale
        try:
            return float(recovered_field.pseudopotential(point_m)) / objective_scale
        except PointOutsideVacuumError:
            return config.invalid_objective_v2_per_m2 / objective_scale

    result = minimize(
        scaled_objective,
        np.asarray(start_m, dtype=float) / extent,
        method="L-BFGS-B",
        bounds=((-1.0, 1.0), (-1.0, 1.0)),
        options={
            "eps": config.optimizer_step_m / extent,
            "ftol": config.optimizer_ftol,
            "maxiter": config.optimizer_max_iterations,
            "maxls": config.optimizer_max_line_search_steps,
        },
    )
    point_m = np.asarray(result.x, dtype=float) * extent
    if not bool(recovered_field.geometry.contains_points(point_m)[0]):
        return None
    try:
        value = float(recovered_field.pseudopotential(point_m))
    except PointOutsideVacuumError:
        return None
    return RefinedCandidate(position_m=point_m, pseudopotential_v2_per_m2=value, optimizer_succeeded=bool(result.success))


def _fast_finite_difference_hessian(
    recovered_field: FastRecoveredField,
    point_m: NDArray[np.float64],
    step_m: float,
) -> NDArray[np.float64] | None:
    x, y = float(point_m[0]), float(point_m[1])
    stencil = np.asarray(
        [
            [x, y],
            [x + step_m, y],
            [x - step_m, y],
            [x, y + step_m],
            [x, y - step_m],
            [x + step_m, y + step_m],
            [x + step_m, y - step_m],
            [x - step_m, y + step_m],
            [x - step_m, y - step_m],
        ]
    )
    if not np.all(recovered_field.geometry.contains_points(stencil)):
        return None
    try:
        values = np.asarray(recovered_field.pseudopotential(stencil), dtype=float)
    except PointOutsideVacuumError:
        return None
    center, x_plus, x_minus, y_plus, y_minus, pp, pm, mp, mm = values
    h2 = step_m**2
    dxx = (x_plus - 2.0 * center + x_minus) / h2
    dyy = (y_plus - 2.0 * center + y_minus) / h2
    dxy = (pp - pm - mp + mm) / (4.0 * h2)
    return np.asarray([[dxx, dxy], [dxy, dyy]], dtype=float)


def _fast_nearest_internal_facet_precomputed(
    internal_indices: NDArray[np.int64],
    starts: NDArray[np.float64],
    vectors: NDArray[np.float64],
    lengths_sq: NDArray[np.float64],
    position_m: NDArray[np.float64],
    mesh_h: float = 0.0,
) -> tuple[float, int]:
    if starts.shape[0] > 5000 and mesh_h > 0.0:
        # Exact spatial pre-filter: a facet inside the central region has length <= ~2e-3 m
        tol = max(4.0 * mesh_h, 2.0e-3)
        mask = (np.abs(starts[:, 0] - position_m[0]) <= tol) & (
            np.abs(starts[:, 1] - position_m[1]) <= tol
        )
        if np.any(mask):
            idx_sub = internal_indices[mask]
            s_sub = starts[mask]
            v_sub = vectors[mask]
            lsq_sub = lengths_sq[mask]
            fractions = np.clip(
                np.einsum("ij,ij->i", position_m - s_sub, v_sub) / lsq_sub,
                0.0,
                1.0,
            )
            projections = s_sub + fractions[:, np.newaxis] * v_sub
            distances = np.linalg.norm(position_m - projections, axis=1)
            local_idx = int(np.argmin(distances))
            d_best = float(distances[local_idx])
            if d_best <= 0.5 * tol:
                return d_best, int(idx_sub[local_idx])
    fractions = np.clip(
        np.einsum("ij,ij->i", position_m - starts, vectors) / lengths_sq,
        0.0,
        1.0,
    )
    projections = starts + fractions[:, np.newaxis] * vectors
    distances = np.linalg.norm(position_m - projections, axis=1)
    local_idx = int(np.argmin(distances))
    return float(distances[local_idx]), int(internal_indices[local_idx])


def run_robust_minima_fast(
    recovered_field: FastRecoveredField,
    potential_v: NDArray[np.float64],
    search_config: MinimaSearchConfig,
    controls: RobustMinimaConfig,
) -> MinimaModeResult:
    """Fast, vectorized, memory-safe equivalent of run_minima_mode(..., mode='robust')."""
    coarse_points, coarse_values, valid_count = _fast_coarse_scan(recovered_field, search_config)
    candidate_points = _detect_candidates(coarse_points, coarse_values, search_config)
    refined_raw: list[tuple[NDArray[np.float64], float, bool]] = []
    for pt in candidate_points:
        r = _fast_refine_candidate(recovered_field, pt, search_config)
        if r is not None:
            refined_raw.append((r.position_m, r.pseudopotential_v2_per_m2, r.optimizer_succeeded))
    unique_tuples = _merge_candidates(refined_raw, search_config.merge_distance_m)
    unique = tuple(
        RefinedCandidate(position_m=item[0], pseudopotential_v2_per_m2=item[1], optimizer_succeeded=item[2])
        for item in unique_tuples
    )

    # Legacy hessian validation counts for diagnostics
    legacy_validated: list[LocalMinimum] = []
    for item in unique:
        h = _fast_finite_difference_hessian(recovered_field, item.position_m, search_config.hessian_step_m)
        if h is not None:
            eig = np.linalg.eigvalsh(h)
            if not np.any(eig <= search_config.minimum_hessian_eigenvalue_v2_per_m4):
                legacy_validated.append(
                    LocalMinimum(item.position_m, item.pseudopotential_v2_per_m2, eig, item.optimizer_succeeded)
                )

    raw_fields = element_electric_fields(recovered_field.mesh, potential_v)
    seeds: list[CandidateSeed] = [
        CandidateSeed(item.position_m, ("recovered-coarse",), 1, item.optimizer_succeeded)
        for item in unique
    ]
    seeds.extend(_vectorized_cell_zero_seeds(recovered_field, search_config))
    for raw_seed in _vectorized_raw_element_seeds(
        recovered_field, raw_fields, search_config, controls.raw_element_source_limit
    ):
        r = _fast_refine_candidate(recovered_field, raw_seed.position_m, search_config)
        if r is not None:
            seeds.append(CandidateSeed(r.position_m, ("raw-element-local-low",), 1, r.optimizer_succeeded))

    # Merge seed sources (exact logic from minima_modes._merge_seed_sources)
    valued = sorted(((float(recovered_field.pseudopotential(s.position_m)), s) for s in seeds), key=lambda x: x[0])
    merged: list[CandidateSeed] = []
    for _, seed in valued:
        match = next(
            (i for i, item in enumerate(merged) if np.linalg.norm(seed.position_m - item.position_m) <= search_config.merge_distance_m),
            None,
        )
        if match is None:
            merged.append(seed)
        else:
            prev = merged[match]
            merged[match] = CandidateSeed(
                position_m=prev.position_m,
                source_names=tuple(sorted(set(prev.source_names + seed.source_names))),
                source_support_count=prev.source_support_count + seed.source_support_count,
                optimizer_succeeded=(prev.optimizer_succeeded or seed.optimizer_succeeded),
            )

    if not merged:
        diagnostics = MinimaDiagnostics(valid_count, len(candidate_points), len(refined_raw), len(unique), len(legacy_validated), tuple(legacy_validated))
        return MinimaModeResult(mode="robust", minima=(), candidates=(), legacy_diagnostics=diagnostics, expected_minima=search_config.expected_minima)

    psi_values = np.asarray([float(recovered_field.pseudopotential(item.position_m)) for item in merged])
    ordered_psi = np.sort(psi_values)
    ref_count = min(search_config.expected_minima, ordered_psi.size)
    candidate_scale = max(float(np.median(ordered_psi[:ref_count])), np.finfo(float).eps * max(float(np.max(ordered_psi)), 1.0))

    mesh = recovered_field.mesh
    mesh_h = float(mesh.param())
    steps = tuple(mesh_h * item for item in controls.hessian_step_mesh_fractions)
    internal_indices = np.flatnonzero(np.all(mesh.f2t >= 0, axis=0)).astype(np.int64)
    facets = mesh.facets[:, internal_indices].T
    pts_p = mesh.p.T
    starts = pts_p[facets[:, 0]]
    vectors = pts_p[facets[:, 1]] - starts
    lengths_sq = np.einsum("ij,ij->i", vectors, vectors)

    cand_positions = np.vstack([s.position_m for s in merged])
    tri_indices = recovered_field.find_triangles(cand_positions)

    quality_list: list[CandidateQualityMetrics] = []
    for cid, (seed, tri_idx) in enumerate(zip(merged, tri_indices, strict=True), start=1):
        position = np.asarray(seed.position_m, dtype=float)
        recovered_psi = float(recovered_field.pseudopotential(position))
        if tri_idx < 0:
            raise PointOutsideVacuumError("candidate lies outside mesh triangulation")
        containing_magnitude = float(np.linalg.norm(raw_fields[:, int(tri_idx)]))
        facet_distance, facet_index = _fast_nearest_internal_facet_precomputed(
            internal_indices, starts, vectors, lengths_sq, position, mesh_h
        )
        adjacent = mesh.f2t[:, facet_index]
        adjacent_fields = raw_fields[:, adjacent]
        adjacent_magnitudes = (
            float(np.linalg.norm(adjacent_fields[:, 0])),
            float(np.linalg.norm(adjacent_fields[:, 1])),
        )
        jump = float(np.linalg.norm(adjacent_fields[:, 0] - adjacent_fields[:, 1]))
        jump_ratio = jump / max(*adjacent_magnitudes, np.finfo(float).tiny)

        eigenvalues = []
        for step in steps:
            h_mat = _fast_finite_difference_hessian(recovered_field, position, step)
            if h_mat is None:
                eigenvalues.append((float("nan"), float("nan")))
            else:
                vals = np.linalg.eigvalsh(h_mat)
                eigenvalues.append((float(vals[0]), float(vals[1])))

        stability, hessian_stable, variation = classify_hessian_stability(
            eigenvalues,
            maximum_variation_ratio=controls.maximum_hessian_eigenvalue_variation_ratio,
        )
        facet_fraction = facet_distance / mesh_h
        facet_sensitive = classify_facet_sensitive(
            facet_fraction,
            jump_ratio,
            hessian_stable,
            distance_threshold=controls.internal_facet_distance_mesh_fraction,
            jump_threshold=controls.adjacent_raw_field_jump_ratio,
        )
        psi_ratio = recovered_psi / max(candidate_scale, np.finfo(float).tiny)
        small_psi = bool(psi_ratio <= controls.maximum_recovered_psi_ratio)
        legacy_facet_flag = bool(
            facet_fraction <= controls.internal_facet_distance_mesh_fraction
            and jump_ratio >= controls.adjacent_raw_field_jump_ratio
        )
        interpolation_sensitive = facet_sensitive or not hessian_stable or not small_psi
        reasons = []
        if not hessian_stable:
            reasons.append(stability)
        if facet_sensitive:
            reasons.append("facet-sensitive-unstable-signature")
        if not small_psi:
            reasons.append("high-recovered-psi-relative-to-candidate-set")
        robust_accepted = not reasons
        if not reasons:
            reasons.append("accepted-stable-low-psi")
        probability = min(
            1.0,
            (0.25 if legacy_facet_flag else 0.0)
            + (0.20 if jump_ratio >= controls.adjacent_raw_field_jump_ratio else 0.0)
            + (0.40 if not hessian_stable else 0.0)
            + (0.15 if not small_psi else 0.0),
        )
        classification = "high" if probability >= 0.60 else "medium" if probability >= 0.30 else "low"
        elec_clearance = float(
            np.min(np.linalg.norm(recovered_field.geometry.centers_m - position, axis=1) - recovered_field.geometry.config.electrode_radius_m)
        )
        quality_list.append(
            CandidateQualityMetrics(
                candidate_id=cid,
                source_names=seed.source_names,
                source_support_count=seed.source_support_count,
                position_m=position.copy(),
                recovered_psi_v2_per_m2=recovered_psi,
                recovered_field_magnitude_v_per_m=float(np.sqrt(recovered_psi)),
                containing_raw_field_magnitude_v_per_m=containing_magnitude,
                adjacent_raw_field_magnitudes_v_per_m=adjacent_magnitudes,
                adjacent_raw_field_jump_v_per_m=jump,
                adjacent_raw_field_jump_ratio=jump_ratio,
                distance_to_internal_facet_m=facet_distance,
                distance_to_internal_facet_over_mesh_h=facet_fraction,
                distance_to_nearest_electrode_m=elec_clearance,
                hessian_steps_m=steps,
                hessian_eigenvalues_v2_per_m4=tuple(eigenvalues),
                hessian_stability_classification=stability,
                hessian_stable=hessian_stable,
                hessian_eigenvalue_variation_ratio=variation,
                recovered_psi_ratio_to_candidate_scale=psi_ratio,
                physically_small_recovered_psi=small_psi,
                facet_sensitive=facet_sensitive,
                legacy_interpolation_flag=legacy_facet_flag or not small_psi,
                interpolation_sensitive=interpolation_sensitive,
                artifact_probability=probability,
                artifact_classification=classification,
                classification_reason=";".join(reasons),
                robust_accepted=robust_accepted,
            )
        )

    candidates = tuple(quality_list)
    minima = select_robust_candidates(candidates, search_config.expected_minima)
    # Mark selected
    tol_sel = 1.0e-12
    from dataclasses import replace

    marked = tuple(
        replace(
            item,
            selected=any(np.linalg.norm(item.position_m - m.position_m) <= tol_sel for m in minima),
        )
        for item in candidates
    )
    diagnostics = MinimaDiagnostics(
        valid_coarse_points=valid_count,
        coarse_candidates=len(candidate_points),
        refined_candidates=len(refined_raw),
        unique_candidates=len(unique),
        hessian_validated_candidates=len(legacy_validated),
        hessian_validated_minima=tuple(sorted(legacy_validated, key=lambda x: x.pseudopotential_v2_per_m2)),
    )
    return MinimaModeResult(
        mode="robust",
        minima=minima,
        candidates=marked,
        legacy_diagnostics=diagnostics,
        expected_minima=search_config.expected_minima,
    )


@dataclass
class ReusableLinearSystem:
    """Assembled stiffness matrix and reusable factorization/preconditioner for one TrapMesh."""

    trap_mesh: TrapMesh
    basis: Basis
    stiffness: csr_matrix
    dirichlet_nodes: NDArray[np.int64]
    free_nodes: NDArray[np.int64]
    k_ff: csr_matrix
    k_fd: csr_matrix
    solver_method: str
    t_assemble_s: float
    t_factor_s: float
    _lu: Any = field(default=None, repr=False)
    _amg: Any = field(default=None, repr=False)

    def solve_for_potentials(
        self,
        electrode_potentials_v: tuple[float, float, float, float],
        outer_potential_v: float,
        solver_config: SolverConfig,
    ) -> tuple[NDArray[np.float64], float, float, float]:
        """Solve for one Dirichlet boundary vector using the pre-factored system."""
        t0 = time.perf_counter()
        n_nodes = self.basis.N
        prescribed = np.zeros(n_nodes, dtype=float)
        for nodes, pot in zip(self.trap_mesh.electrode_boundary_nodes_by_electrode, electrode_potentials_v, strict=True):
            prescribed[nodes] = pot
        prescribed[self.trap_mesh.outer_boundary_nodes] = outer_potential_v

        u_d = prescribed[self.dirichlet_nodes]
        rhs_free = -(self.k_fd @ u_d)

        if self.solver_method == "direct_splu":
            u_f = self._lu.solve(rhs_free)
        elif self.solver_method == "amg_cg":
            M = self._amg.aspreconditioner(cycle="V")
            u_f, info = cg(self.k_ff, rhs_free, M=M, rtol=1.0e-12, atol=0.0, maxiter=500)
            if info != 0:
                raise RuntimeError(f"pyamg+cg failed to converge (info={info})")
        else:
            raise ValueError(f"unknown solver_method: {self.solver_method}")

        potential = prescribed.copy()
        potential[self.free_nodes] = u_f
        t_solve = time.perf_counter() - t0

        # Residual and discrete max-principle verification
        residual_vec = self.stiffness @ potential
        denom = max(float(np.linalg.norm(rhs_free)), np.finfo(float).tiny)
        rel_res = float(np.linalg.norm(residual_vec[self.free_nodes]) / denom)
        b_err = float(np.max(np.abs(potential[self.dirichlet_nodes] - u_d)))

        if not np.all(np.isfinite(potential)):
            raise RuntimeError("the FEM solution contains non-finite values")
        if rel_res > solver_config.relative_residual_tolerance:
            raise RuntimeError(f"relative free-node residual {rel_res:.3e} exceeds tolerance")
        if b_err > solver_config.maximum_principle_tolerance_v:
            raise RuntimeError("Dirichlet boundary values were not imposed accurately")
        lower = float(np.min(u_d))
        upper = float(np.max(u_d))
        tol = solver_config.maximum_principle_tolerance_v
        if float(np.min(potential)) < lower - tol:
            raise RuntimeError("FEM potential violates the discrete minimum principle")
        if float(np.max(potential)) > upper + tol:
            raise RuntimeError("FEM potential violates the discrete maximum principle")

        return potential, rel_res, b_err, t_solve


def prepare_reusable_system(
    trap_mesh: TrapMesh,
    solver_mode: str = "auto",
) -> ReusableLinearSystem:
    """Assemble stiffness K once and build LU factorization (or AMG preconditioner)."""
    t0 = time.perf_counter()
    basis = Basis(trap_mesh.mesh, ElementTriP1())
    stiffness = csr_matrix(asm(laplace, basis))
    dirichlet_nodes = np.union1d(trap_mesh.electrode_boundary_nodes, trap_mesh.outer_boundary_nodes)
    free_nodes = np.setdiff1d(np.arange(basis.N, dtype=np.int64), dirichlet_nodes)
    k_ff = stiffness[free_nodes][:, free_nodes].tocsr()
    k_fd = stiffness[free_nodes][:, dirichlet_nodes].tocsr()
    t_assemble = time.perf_counter() - t0

    t1 = time.perf_counter()
    use_amg = solver_mode == "amg_cg" or (solver_mode == "auto" and free_nodes.size > 600_000)
    lu = None
    amg = None
    if use_amg:
        if pyamg is None:
            raise RuntimeError("pyamg is required for amg_cg solver mode")
        method = "amg_cg"
        amg = pyamg.smoothed_aggregation_solver(k_ff)
    else:
        method = "direct_splu"
        lu = splu(k_ff.tocsc())
    t_factor = time.perf_counter() - t1

    return ReusableLinearSystem(
        trap_mesh=trap_mesh,
        basis=basis,
        stiffness=stiffness,
        dirichlet_nodes=dirichlet_nodes,
        free_nodes=free_nodes,
        k_ff=k_ff,
        k_fd=k_fd,
        solver_method=method,
        t_assemble_s=t_assemble,
        t_factor_s=t_factor,
        _lu=lu,
        _amg=amg,
    )


def match_minima_optimal(
    pts_a_m: NDArray[np.float64],
    pts_b_m: NDArray[np.float64],
) -> dict[str, Any]:
    """Optimal permutation matching between two 2D point sets (e.g. 3x2) via linear_sum_assignment."""
    a = np.asarray(pts_a_m, dtype=float)
    b = np.asarray(pts_b_m, dtype=float)
    if a.ndim != 2 or b.ndim != 2 or a.shape[1] != 2 or b.shape[1] != 2 or a.shape[0] != b.shape[0]:
        raise ValueError("pts_a_m and pts_b_m must have identical shape (k, 2)")
    k = a.shape[0]
    diff = a[:, np.newaxis, :] - b[np.newaxis, :, :]
    dist_m = np.linalg.norm(diff, axis=2)
    row_ind, col_ind = linear_sum_assignment(dist_m)
    matched_dists_um = 1.0e6 * dist_m[row_ind, col_ind]
    return {
        "row_indices": [int(i) for i in row_ind],
        "col_indices": [int(j) for j in col_ind],
        "distances_um": [float(d) for d in matched_dists_um],
        "mean_um": float(np.mean(matched_dists_um)),
        "rms_um": float(np.sqrt(np.mean(np.square(matched_dists_um)))),
        "median_um": float(np.median(matched_dists_um)),
        "max_um": float(np.max(matched_dists_um)),
    }


def evaluate_fem_configuration(
    fem_displacements_m: ArrayLike,
    *,
    central_mesh_size_mm: float = 0.10,
    electrode_boundary_mesh_size_mm: float = 0.10,
    outer_mesh_size_mm: float = 2.0,
    mesh_size_min_m: float | None = None,
    mesh_size_max_m: float | None = None,
    solver_mode: str = "auto",
    ambiguity_threshold_m: float = DEFAULT_AMBIGUOUS_MINIMUM_DISTANCE_M,
    compute_in_phase: bool = True,
    compute_opposite_phase: bool = False,
    extract_hessians: bool = False,
    return_field_snapshot: bool = False,
    keep_gmsh_alive: bool = True,
) -> dict[str, Any]:
    """Run full FEM pipeline for one geometry, optionally reusing factorization for opposite-phase."""
    t_start = time.perf_counter()
    fem_arr = np.asarray(fem_displacements_m, dtype=float).reshape(4, 2)
    cfg_in = build_stage2_forward_config(
        central_mesh_size_mm=central_mesh_size_mm,
        electrode_boundary_mesh_size_mm=electrode_boundary_mesh_size_mm,
        outer_mesh_size_mm=outer_mesh_size_mm,
        electrode_potentials_v=None,
        expected_minima=3,
    )
    robust_cfg = RobustMinimaConfig()

    # Geometry check
    try:
        geometry = build_geometry_from_absolute_displacements(cfg_in.geometry, fem_arr)
    except ValueError as err:
        return {
            "ok": False,
            "solver_status": "geometry_invalid",
            "status": "geometry_overlap",
            "rejection_reason": str(err),
            "error_type": type(err).__name__,
            "error_message": str(err),
            "node_count": 0,
            "triangle_count": 0,
            "t_mesh_s": 0.0,
            "t_assemble_s": 0.0,
            "t_factor_s": 0.0,
            "t_solve_s": 0.0,
            "t_minima_s": 0.0,
            "t_total_s": time.perf_counter() - t_start,
            "peak_rss_mb": current_rss_mb(),
        }

    # Mesh generation
    t_m0 = time.perf_counter()
    try:
        trap_mesh = generate_stage2_mesh(
            geometry,
            cfg_in.mesh,
            mesh_size_min_m=mesh_size_min_m,
            mesh_size_max_m=mesh_size_max_m,
            keep_gmsh_alive=keep_gmsh_alive,
        )
    except Exception as err:
        return {
            "ok": False,
            "solver_status": "mesh_failed",
            "status": "solver_failed",
            "rejection_reason": f"mesh_failed: {err}",
            "error_type": type(err).__name__,
            "error_message": str(err),
            "node_count": 0,
            "triangle_count": 0,
            "t_mesh_s": time.perf_counter() - t_m0,
            "t_assemble_s": 0.0,
            "t_factor_s": 0.0,
            "t_solve_s": 0.0,
            "t_minima_s": 0.0,
            "t_total_s": time.perf_counter() - t_start,
            "peak_rss_mb": current_rss_mb(),
        }
    t_mesh_s = time.perf_counter() - t_m0

    # Matrix assembly & factorization
    try:
        sys_lin = prepare_reusable_system(trap_mesh, solver_mode=solver_mode)
    except Exception as err:
        return {
            "ok": False,
            "solver_status": "assembly_or_factor_failed",
            "status": "solver_failed",
            "rejection_reason": f"assembly_or_factor_failed: {err}",
            "error_type": type(err).__name__,
            "error_message": str(err),
            "node_count": trap_mesh.number_of_nodes,
            "triangle_count": trap_mesh.number_of_triangles,
            "t_mesh_s": t_mesh_s,
            "t_assemble_s": 0.0,
            "t_factor_s": 0.0,
            "t_solve_s": 0.0,
            "t_minima_s": 0.0,
            "t_total_s": time.perf_counter() - t_start,
            "peak_rss_mb": current_rss_mb(),
        }

    out: dict[str, Any] = {
        "ok": True,
        "solver_status": "solved",
        "solver_method": sys_lin.solver_method,
        "node_count": trap_mesh.number_of_nodes,
        "triangle_count": trap_mesh.number_of_triangles,
        "t_mesh_s": t_mesh_s,
        "t_assemble_s": sys_lin.t_assemble_s,
        "t_factor_s": sys_lin.t_factor_s,
        "t_solve_s": 0.0,
        "t_minima_s": 0.0,
    }

    if compute_in_phase:
        try:
            pot, rel_res, b_err, t_sol = sys_lin.solve_for_potentials(
                cfg_in.geometry.resolved_electrode_potentials_v,
                cfg_in.geometry.config.outer_potential_v if hasattr(cfg_in.geometry, "config") else cfg_in.geometry.outer_potential_v,
                cfg_in.solver,
            )
            t_min0 = time.perf_counter()
            nodal_e = recover_nodal_electric_field(trap_mesh.mesh, pot)
            rec = FastRecoveredField(geometry, trap_mesh.mesh, nodal_e)
            res = run_robust_minima_fast(rec, pot, cfg_in.minima, robust_cfg)
            t_min_s = time.perf_counter() - t_min0

            positions = (
                sort_points_by_polar_angle(np.vstack([m.position_m for m in res.minima]))
                if res.minima
                else np.empty((0, 2), dtype=float)
            )
            n_detected = int(res.accepted_candidates)
            pairwise = minimum_pairwise_distance_m(positions) if positions.shape[0] >= 2 else float("nan")
            if n_detected < 3:
                status = "fewer_than_three_minima"
                rej_reason = f"accepted_candidates={n_detected} (<3)"
            elif n_detected > 3:
                # Note: select_robust_candidates caps at expected_minima=3, but accepted_candidates > 3!
                status = "more_than_three_minima"
                rej_reason = f"accepted_candidates={n_detected} (>3)"
            elif positions.shape != (3, 2):
                status = "not_exactly_three_minima"
                rej_reason = f"positions_shape={positions.shape}"
            elif pairwise < ambiguity_threshold_m:
                status = "ambiguous_branch"
                rej_reason = f"min_pairwise_distance_m={pairwise:.6e} < {ambiguity_threshold_m:.6e}"
            else:
                status = "accepted"
                rej_reason = ""

            out["t_solve_s"] += t_sol
            out["t_minima_s"] += t_min_s
            out["in_phase"] = {
                "solver_status": "solved",
                "relative_free_residual": rel_res,
                "boundary_error_v": b_err,
                "accepted_candidate_count": n_detected,
                "rejected_candidate_count": int(res.rejected_candidates),
                "total_candidate_count": int(len(res.candidates)),
                "selected_interpolation_sensitive_count": int(res.selected_interpolation_sensitive),
                "minima_m": positions.tolist(),
                "min_pairwise_distance_m": None if not math.isfinite(pairwise) else float(pairwise),
                "psi_values": [float(m.pseudopotential_v2_per_m2) for m in res.minima],
                "hessian_eigenvalues": [m.hessian_eigenvalues_v2_per_m4.tolist() for m in res.minima],
                "status": status,
                "rejection_reason": rej_reason,
                "t_solve_s": t_sol,
                "t_minima_s": t_min_s,
            }
            out["status"] = status
            out["rejection_reason"] = rej_reason
            if extract_hessians and res.minima:
                h_list = []
                for m in res.minima:
                    h_mat = _fast_finite_difference_hessian(rec, m.position_m, cfg_in.minima.hessian_step_m)
                    h_list.append(h_mat.tolist() if h_mat is not None else None)
                out["in_phase"]["hessian_matrices"] = h_list
            if return_field_snapshot:
                out["in_phase_snapshot"] = {
                    "points_m": trap_mesh.mesh.p.copy(),
                    "triangles": trap_mesh.mesh.t.copy(),
                    "potential_v": pot.copy(),
                    "nodal_e": nodal_e.copy(),
                    "electrode_centers_m": geometry.centers_m.copy(),
                }
        except Exception as err:
            out["ok"] = False
            out["solver_status"] = "solve_or_minima_failed"
            out["status"] = "solver_failed"
            out["rejection_reason"] = f"{type(err).__name__}: {err}"
            out["error_type"] = type(err).__name__
            out["error_message"] = str(err)

    if compute_opposite_phase and out.get("solver_status") == "solved":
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
            t_min_opp = time.perf_counter() - t_min0

            opp_pos = (
                np.vstack([m.position_m for m in res_opp.minima])
                if res_opp.minima
                else np.empty((0, 2), dtype=float)
            )
            opp_n = int(res_opp.accepted_candidates)
            opp_status = "accepted" if (opp_n == 1 and opp_pos.shape == (1, 2)) else f"opp_candidates_{opp_n}"
            opp_dict: dict[str, Any] = {
                "solver_status": "solved",
                "relative_free_residual": rel_res_opp,
                "boundary_error_v": b_err_opp,
                "accepted_candidate_count": opp_n,
                "rejected_candidate_count": int(res_opp.rejected_candidates),
                "minima_m": opp_pos.tolist(),
                "psi_values": [float(m.pseudopotential_v2_per_m2) for m in res_opp.minima],
                "hessian_eigenvalues": [m.hessian_eigenvalues_v2_per_m4.tolist() for m in res_opp.minima],
                "status": opp_status,
                "t_solve_s": t_sol_opp,
                "t_minima_s": t_min_opp,
            }
            if extract_hessians and res_opp.minima:
                h_opp = _fast_finite_difference_hessian(rec_opp, res_opp.minima[0].position_m, cfg_opp.minima.hessian_step_m)
                opp_dict["hessian_matrix"] = h_opp.tolist() if h_opp is not None else None
            out["t_solve_s"] += t_sol_opp
            out["t_minima_s"] += t_min_opp
            out["opposite_phase"] = opp_dict
        except Exception as err:
            out["opposite_phase"] = {
                "solver_status": "failed",
                "status": "solver_failed",
                "error_type": type(err).__name__,
                "error_message": str(err),
            }

    node_count_val = trap_mesh.number_of_nodes
    del sys_lin, trap_mesh
    if node_count_val > 80_000:
        gc.collect()

    out["t_total_s"] = time.perf_counter() - t_start
    out["peak_rss_mb"] = current_rss_mb()
    return out
