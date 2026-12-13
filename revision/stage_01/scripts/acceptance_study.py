"""Prepare independent proposal-level acceptance study; NEVER runs FEM by default.

Run --prepare-only to write the proposed inputs/protocol. Stage 2 separately
authorizes --execute. Every proposal has an atomic JSON record, including errors.
No target number of accepted samples, no replacement of rejected proposals.
"""
from common import *
import argparse
import pickle, subprocess
from dataclasses import asdict

def classify(success, n_minima, distance_m, geometry_valid=True):
    if not geometry_valid: return 'geometry_invalid'
    if not success: return 'pipeline_failure_stage_unresolved'
    if n_minima<3: return 'fewer_than_three'
    if n_minima>3: return 'more_than_three'
    if distance_m<.00015: return 'insufficient_separation'
    return 'accepted'

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--n',type=int,default=1000)
    parser.add_argument('--seed',type=int,default=159400)
    group=parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare-only',action='store_true')
    group.add_argument('--execute',action='store_true')
    parser.add_argument('--output',type=Path,default=BASE/'results/acceptance_audit/independent_study')
    a=parser.parse_args()
    if not 1<=a.n<=1000: parser.error('This protocol caps proposals at 1000. Any larger campaign needs a separately reviewed protocol.')
    folder=a.output; folder.mkdir(parents=True,exist_ok=True)
    p=np.random.default_rng(a.seed).uniform(-500e-6,500e-6,(a.n,8))
    proposals=pd.DataFrame(p,columns=TARGET_COLUMNS); proposals.insert(0,'proposal_id',np.arange(1,a.n+1))
    config_path=folder/'protocol.json'
    from rf_trap_forward.synthetic_dataset import practical_generator_forward_config
    from rf_trap_forward.minima_modes import RobustMinimaConfig
    config=practical_generator_forward_config('practical'); robust=RobustMinimaConfig()
    frozen=dict(n=a.n,seed=a.seed,uniform_bounds_m=[-.0005,.0005],threshold_m=.00015,
        proposal_order='fixed before FEM; one solve per proposed configuration; no replacement',workers=1,
        forward_config=asdict(config),robust_minima_config=asdict(robust),
        note='Independent current-pipeline study, not recovery of historical acceptance rate. Dedicated fresh-process worker records geometry, mesh, Laplace, recovery and detection failures separately; crash/timeout stages remain explicitly unresolved.')
    frozen=json.loads(json.dumps(frozen))
    if config_path.exists():
        old=json.loads(config_path.read_text())
        if old!=frozen:
            assert not (folder/'attempts').exists(),'Existing results: use a new output directory'
            assert {k:v for k,v in old.items() if k!='note'}=={k:v for k,v in frozen.items() if k!='note'},'Numerical protocol differs: use a new output directory'
            json_out(config_path,frozen)  # Documentation-only update before any FEM execution.
    else:
        csv_out(folder/'proposals.csv',proposals); json_out(config_path,frozen)
    if a.prepare_only:
        log(f'I independent study prepared only: {a.n} proposals; NO FEM executed'); return
    from rf_trap_forward.geometry import build_geometry_from_absolute_displacements
    # Output files are per proposal to avoid losing records on interruption.
    rows=[]
    for i,w in enumerate(p,1):
        path=folder/f'attempts/{i:06}.json'
        if path.exists(): rows.append(json.loads(path.read_text())); continue
        f=fem(w); record=dict(proposal_id=i,seed=a.seed,w_displacements_m=w.tolist(),f_displacements_m=f.tolist())
        t=time.perf_counter()
        try:
            try: build_geometry_from_absolute_displacements(config.geometry,f.reshape(4,2))
            except ValueError as e:
                record.update(status='geometry_invalid',error=str(e),successful_fem=False)
            else:
                proc=subprocess.run([sys.executable,str(BASE/'scripts/acceptance_worker.py')],
                    input=pickle.dumps((f.reshape(4,2),config,robust)),stdout=subprocess.PIPE,stderr=subprocess.PIPE,timeout=900)
                if proc.returncode!=0: raise RuntimeError(f'Worker exit {proc.returncode}: '+proc.stderr.decode(errors='replace'))
                sol=pickle.loads(proc.stdout); pos=np.asarray(sol.get('minima_positions_m',[])).reshape(-1,2)
                dist=separation(pos.reshape(1,6))[0] if pos.shape==(3,2) else np.nan
                if sol['ok']:
                    status=classify(True,sol['accepted_candidate_count'],dist)
                    if sol['accepted_candidate_count']==3 and pos.shape!=(3,2): status='detection_inconsistent'
                else:
                    status={'geometry':'geometry_invalid','mesh':'mesh_failure','laplace_solve':'numerical_solver_failure',
                        'field_recovery':'field_recovery_failure','minimum_detection':'minimum_detection_failure'}.get(sol['failure_stage'],'pipeline_failure_stage_unresolved')
                record.update(status=status,successful_pipeline=sol['ok'],successful_fem=sol['successful_fem'],
                    failure_stage=sol.get('failure_stage'),solve_result=sol,minimum_separation_m=dist)
        except Exception as e:
            record.update(status='worker_exception',successful_fem=None,error_type=type(e).__name__,error=str(e))
        record['elapsed_seconds']=time.perf_counter()-t
        json_out(path,record); rows.append(record)
        statuses=pd.Series([r['status'] for r in rows]).value_counts().to_dict()
        json_out(folder/'progress.json',dict(completed_attempts=len(rows),planned_attempts=a.n,status_counts=statuses,
            acceptance_rate_completed=statuses.get('accepted',0)/len(rows)))
        log(f'I independent attempt {i}/{a.n}: {record["status"]}')
    # Wilson interval conditional on fixed-n independent proposals.
    accepted=sum(r['status']=='accepted' for r in rows); n=len(rows); z=1.959963984540054
    center=(accepted/n+z*z/(2*n))/(1+z*z/n); half=z*np.sqrt((accepted/n)*(1-accepted/n)/n+z*z/(4*n*n))/(1+z*z/n)
    json_out(folder/'final_summary.json',dict(attempts=n,accepted=accepted,acceptance_rate=accepted/n,wilson_ci95=[center-half,center+half],status_counts=statuses))

if __name__=='__main__': main()
