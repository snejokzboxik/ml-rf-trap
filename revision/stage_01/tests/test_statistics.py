"""Independent analytic and sklearn checks of scientific utility behavior."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from common import *
import pytest
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from acceptance_study import classify

def test_coordinate_and_position_units_and_rmse_aggregation():
    y=np.zeros((2,8)); p=np.zeros_like(y); p[0,:]=np.tile([3,4],4)*1e-6
    m=metrics(y,p)
    assert m['coordinate_mae_um']==pytest.approx(1.75)
    assert m['coordinate_rmse_um']==pytest.approx(2.5)
    assert m['mean_position_error_um']==pytest.approx(2.5)
    assert m['max_position_error_um']==pytest.approx(5)
    assert m['max_coordinate_error_um']==pytest.approx(4)

def test_paired_cluster_bootstrap_keeps_components_and_models_together():
    # Two perfectly dependent configurations; mixed samples have average MSE=50
    # and RMSE=sqrt(50), rather than the incorrect mean per-config RMSE of 5.
    loss=np.zeros((2,2,3)); loss[1,0]=[10,100,20]; loss[:,1]=loss[:,0]
    b=bootstrap_losses(loss,n_resamples=1000,seed=6,batch=17)
    assert np.array_equal(b[:,0],b[:,1])
    assert set(np.round(b[:,0,0],6))=={0,5,10}
    ix=b[:,0,0]==5
    assert np.allclose(b[ix,0,1],np.sqrt(50))
    assert np.array_equal(b,bootstrap_losses(loss,1000,6,batch=31))

def test_metric_agreement_with_sklearn_and_fem_invariance():
    rng=np.random.default_rng(2); y=rng.normal(size=(53,8))*1e-4; p=y+rng.normal(size=y.shape)*1e-5
    m=metrics(y,p); mf=metrics(fem(y),fem(p))
    assert m==pytest.approx(mf)
    assert m['coordinate_mae_um']==pytest.approx(mean_absolute_error(y,p)*1e6)
    assert m['coordinate_rmse_um']==pytest.approx(np.sqrt(mean_squared_error(y,p))*1e6)
    cm=component_metrics(y,p,'x')
    assert [r['r2'] for r in cm]==pytest.approx(r2_score(fem(y),fem(p),multioutput='raw_values'))
    assert fem(np.arange(8)) .tolist()==[-4,-5,0,-1,-6,-7,-2,-3]

def test_ordering_boundary_and_distance_are_geometric():
    X=np.array([[1,1e-6,-1,1,0,-1]],float)
    p=ordered(X); assert np.array_equal(p,X)
    noisy=X.copy(); noisy[0,1]=-1e-6
    assert not np.array_equal(ordered(noisy),noisy)
    assert np.allclose(np.sort(ordered(noisy).reshape(3,2),axis=0),np.sort(noisy.reshape(3,2),axis=0))
    assert separation(np.array([[0,0,3,0,0,4]]))[0]==3

@pytest.mark.parametrize('success,n,d,expected',[(False,3,.001,'pipeline_failure_stage_unresolved'),(True,2,.001,'fewer_than_three'),(True,4,.001,'more_than_three'),(True,3,.000149,'insufficient_separation'),(True,3,.00015,'accepted')])
def test_acceptance_protocol_distinguishes_rejection_reasons(success,n,d,expected):
    assert classify(success,n,d)==expected

def test_saved_reproduction_agrees_with_independent_calculation():
    table=pd.read_csv(BASE/'results/reproduction/metrics.csv').set_index('model')
    for n in NAMES:
        b=load_prediction(n); y=b['truth_w_m']; p=b['prediction_w_m']
        a=np.abs(p-y)*1e6; v=np.hypot((p-y)[:,0::2],(p-y)[:,1::2])*1e6
        assert np.array_equal(b['residual_w_um'],(p-y)*1e6)
        assert table.loc[n,'coordinate_mae_um']==pytest.approx(mean_absolute_error(y,p)*1e6,rel=1e-10)
        assert table.loc[n,'coordinate_rmse_um']==pytest.approx(np.sqrt(mean_squared_error(y,p))*1e6,rel=1e-10)
        assert table.loc[n,'mean_position_error_um']==pytest.approx(v.mean(),rel=1e-10)
        assert table.loc[n,'p95_position_error_um']==pytest.approx(np.quantile(v,.95),rel=1e-10)

def test_training_selection_disjoint_from_evaluation():
    d,X,y,tr,te=load_data(); path=BASE/'results/hyperparameter_search/training_only_selection_indices.npz'
    b=np.load(path); fit=b['fit_indices']; val=b['validation_indices']
    assert not set(fit)&set(val); assert not set(np.r_[fit,val])&set(te)
    assert set(np.r_[fit,val])==set(tr)

@pytest.mark.parametrize('bad',[np.zeros((0,8)),np.zeros((2,7)),np.full((2,8),np.nan)])
def test_metrics_reject_bad_data(bad):
    with pytest.raises(ValueError): metrics(bad,bad)

def test_measurement_protocol_has_complete_realizations_and_unchanged_truth():
    d,X,y,tr,te=load_data()
    f=pd.read_csv(BASE/'results/noise_robustness/realizations.csv')
    for n in NAMES:
        h=f[f.model==n]
        assert h.groupby('sigma_um').size().to_dict()=={0:1,5:20,10:20,25:20,50:20}
    for folder,key in [('noise_robustness','sigma50_r00'),('systematic_bias','bias50_a45'),('systematic_bias','combined_s25_b25_a45_r00')]:
        b=np.load(BASE/f'results/{folder}/{key}_predictions.npz')
        assert b['prediction_w_m'].shape==(4,10395,8)
        assert np.array_equal(b['truth_w_m'],y[te])
        assert np.array_equal(b['sample_id'],d.sample_id.to_numpy()[te])
        assert np.array_equal(b['ordered_input_m'],ordered(b['measured_input_m']))
    b=np.load(BASE/'results/systematic_bias/bias50_a45_predictions.npz')
    delta=(b['measured_input_m']-X[te]).reshape(-1,3,2)
    assert np.allclose(delta[:,0],delta[:,1],rtol=0,atol=2e-18)
    assert np.allclose(delta[:,1],delta[:,2],rtol=0,atol=2e-18)
    assert np.allclose(np.linalg.norm(delta,axis=2),50e-6,rtol=0,atol=2e-18)
    # An input-independent baseline must not change under any perturbation.
    h=f[f.model=='training_mean']
    assert np.ptp(h.coordinate_mae_um)==0

@pytest.mark.parametrize('seed',[159180,159181,159182])
def test_learning_subsets_nested_and_evaluation_disjoint(seed):
    d,X,y,tr,te=load_data(); previous=set()
    for n in [800,4000,8000,16000,23996,41579]:
        b=np.load(BASE/f'results/learning_curves/mlp_n{n}_s{seed}_indices.npz'); ix=set(b['training_indices'])
        assert len(ix)==n and previous<=ix and not ix&set(te)
        previous=ix
    assert previous==set(tr)

def test_hyperparameters_selected_by_common_training_validation_only():
    scores=pd.read_csv(BASE/'results/hyperparameter_search/validation_scores.csv')
    selected=json.loads((BASE/'results/hyperparameter_search/selected_parameters.json').read_text())
    assert scores.groupby('model').size().to_dict()=={'mlp':6,'random_forest':6,'ridge':7}
    for n in NAMES[:3]:
        g=scores[scores.model==n]
        assert selected[n]['candidate']==g.loc[g.coordinate_mae_um.idxmin(),'candidate']
        assert selected[n]['coordinate_mae_um']==pytest.approx(g.coordinate_mae_um.min(),rel=1e-10)

def test_all_candidate_validation_maes_recalculate_without_refitting():
    scores=pd.read_csv(BASE/'results/hyperparameter_search/validation_scores.csv')
    ids=np.load(BASE/'results/hyperparameter_search/training_only_selection_indices.npz')['validation_indices']
    d,X,y,tr,te=load_data()
    for _,row in scores.iterrows():
        b=np.load(BASE/f'results/hyperparameter_search/validation_predictions/{row.model}_{int(row.candidate)}_predictions.npz')
        assert np.array_equal(b['row_index'],ids) and not set(b['row_index'])&set(te)
        assert np.array_equal(b['truth_w_m'],y[ids])
        assert row.coordinate_mae_um==pytest.approx(mean_absolute_error(b['truth_w_m'],b['prediction_w_m'])*1e6,rel=1e-10)

@pytest.mark.parametrize('failed_phase,successful_fem',[('geometry',False),('mesh',False),('laplace_solve',False),('field_recovery',True),('minimum_detection',True),(None,True)])
def test_future_acceptance_worker_records_solver_and_detection_failures_separately(monkeypatch,failed_phase,successful_fem):
    # Synthetic control-flow tests only: every numerical/FEM operation is mocked.
    import acceptance_worker as w
    from types import SimpleNamespace as NS
    config=NS(geometry=None,mesh=None,solver=None,minima=None)
    functions={'geometry':'build_geometry_from_absolute_displacements','mesh':'generate_mesh','laplace_solve':'solve_potential',
        'field_recovery':'recover_field','minimum_detection':'run_minima_mode'}
    outputs={'geometry':object(),'mesh':NS(number_of_nodes=3,number_of_triangles=1),
        'laplace_solve':NS(potential_v=np.zeros(3),relative_free_residual=0), 'field_recovery':object(),
        'minimum_detection':NS(minima=[NS(position_m=np.array(v)) for v in [[0,0],[1,0],[0,1]]],accepted_candidates=3,rejected_candidates=0,candidates=[1,2,3])}
    for phase,func in functions.items():
        def fake(*args,_phase=phase,**kwargs):
            if _phase==failed_phase: raise RuntimeError('controlled failure')
            return outputs[_phase]
        monkeypatch.setattr(w,func,fake)
    outcome=w.evaluate_case(np.zeros((4,2)),config,None)
    assert outcome['successful_fem']==successful_fem
    assert outcome['ok']==(failed_phase is None)
    if failed_phase: assert outcome['failure_stage']==failed_phase
    else: assert len(outcome['minima_positions_m'])==3 and outcome['accepted_candidate_count']==3

def test_delivery_time_uses_persisted_start_not_rewritten_git_config():
    from package_results import start_epoch
    import tempfile
    with tempfile.TemporaryDirectory(prefix='.time-test-',dir=BASE/'tests') as name:
        tmp=Path(name).resolve(); assert tmp.parent==(BASE/'tests').resolve()
        saved=tmp/'execution_summary.json'; config=tmp/'config'
        saved.write_text(json.dumps({'clone_time_epoch':1234.5})); config.write_text('newly rewritten config')
        assert start_epoch(saved,config)==1234.5
        config.write_text('rewritten again by branch tracking setup')
        assert start_epoch(saved,config)==1234.5

def test_archive_time_can_be_read_without_a_git_directory():
    from package_results import start_epoch
    import tempfile
    with tempfile.TemporaryDirectory(prefix='.time-test-',dir=BASE/'tests') as name:
        tmp=Path(name).resolve(); assert tmp.parent==(BASE/'tests').resolve()
        saved=tmp/'execution_summary.json'
        saved.write_text(json.dumps({'clone_time_epoch':5678.5}))
        assert start_epoch(saved,tmp/'nonexistent-config')==5678.5
