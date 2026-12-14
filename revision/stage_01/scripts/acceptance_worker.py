"""Future Stage 2 fresh-process solve with explicit failure-phase evidence.

Not invoked in Stage 1. Numerical utilities are imported unchanged from the
original repository; only their execution phases and diagnostics are recorded.
"""
import sys,time,pickle,traceback
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'src'))
import numpy as np
from rf_trap_forward.geometry import build_geometry_from_absolute_displacements
from rf_trap_forward.mesh import generate_mesh
from rf_trap_forward.solver import solve_potential
from rf_trap_forward.field import recover_field
from rf_trap_forward.minima_modes import run_minima_mode

def evaluate_case(displacements,config,robust_config):
    phase='geometry'; timings={}; started=time.perf_counter(); successful_fem=False
    try:
        t=time.perf_counter(); geometry=build_geometry_from_absolute_displacements(config.geometry,displacements); timings[phase]=time.perf_counter()-t
        phase='mesh'; t=time.perf_counter(); mesh=generate_mesh(geometry,config.mesh); timings[phase]=time.perf_counter()-t
        phase='laplace_solve'; t=time.perf_counter(); solution=solve_potential(geometry,mesh,config.solver); timings[phase]=time.perf_counter()-t
        successful_fem=True
        phase='field_recovery'; t=time.perf_counter(); recovered=recover_field(solution); timings[phase]=time.perf_counter()-t
        phase='minimum_detection'; t=time.perf_counter()
        robust=run_minima_mode(recovered,solution.potential_v,config.minima,mode='robust',robust_config=robust_config)
        timings[phase]=time.perf_counter()-t
        positions=np.vstack([m.position_m for m in robust.minima]) if robust.minima else np.empty((0,2))
        return dict(ok=True,successful_fem=True,accepted_candidate_count=robust.accepted_candidates,
            rejected_candidate_count=robust.rejected_candidates,total_candidate_count=len(robust.candidates),
            minima_positions_m=positions.tolist(),node_count=mesh.number_of_nodes,triangle_count=mesh.number_of_triangles,
            relative_free_residual=solution.relative_free_residual,phase_seconds=timings,runtime_seconds=time.perf_counter()-started)
    except Exception as error:
        return dict(ok=False,successful_fem=successful_fem,failure_stage=phase,error_type=type(error).__name__,
            error_message=str(error),traceback=traceback.format_exc(),phase_seconds=timings,runtime_seconds=time.perf_counter()-started)

if __name__=='__main__':
    args=pickle.loads(sys.stdin.buffer.read())
    sys.stdout.buffer.write(pickle.dumps(evaluate_case(*args)))
