"""Independently recalculate saved results; fail closed on inconsistencies."""
from common import *
from sklearn.metrics import mean_absolute_error,mean_squared_error,r2_score
import time

def independent(y,p):
    e=(p-y)*1e6; a=np.abs(e); v=np.hypot(e[:,0::2],e[:,1::2])
    return dict(coordinate_mae_um=mean_absolute_error(y,p)*1e6,
        coordinate_rmse_um=np.sqrt(mean_squared_error(y,p))*1e6,
        max_coordinate_error_um=np.max(a),p95_absolute_coordinate_error_um=np.percentile(a,95),
        mean_position_error_um=np.average(v),median_position_error_um=np.percentile(v,50),
        p95_position_error_um=np.percentile(v,95),max_position_error_um=np.max(v),
        mean_component_r2=r2_score(y,p,multioutput='uniform_average'))

def close(a,b):
    if not np.isclose(a,b,rtol=2e-10,atol=2e-9,equal_nan=True): raise AssertionError((a,b))

def verify():
    start=time.perf_counter(); count=0; cases=0; checks=[]
    d,X,y,tr,te=load_data(); ids=d.sample_id.to_numpy()[te]
    original_manifest=pd.read_csv(BASE/'environment/original_file_manifest.csv')
    for _,r in original_manifest.iterrows():
        path=ROOT/('README.original.md' if r.path=='README.md' and (ROOT/'README.original.md').exists() else r.path)
        content=path.read_bytes()
        if r.path=='.gitignore':
            # Additional Stage 2/3 rules follow the original byte sequence.
            content=content.split(b'# Stage 2 large checkpoint databases')[0].rstrip()+b'\n'
        candidates=[content, content.replace(b'\r\n', b'\n').replace(b'\n', b'\r\n')]
        assert any(hashlib.sha256(b).hexdigest()==r.sha256 for b in candidates), f'Original changed: {r.path}'
    checks.append('Public baseline files match SHA-256 inventory, including the original ignore rules')
    for category,table in [('reproduction','metrics.csv'),('hyperparameter_search','evaluation_metrics.csv')]:
        frame=pd.read_csv(BASE/f'results/{category}/{table}')
        for _,row in frame.iterrows():
            b=load_prediction(row.model,category); assert np.array_equal(b['sample_id'],ids); assert np.array_equal(b['row_index'],te)
            assert np.array_equal(b['truth_w_m'],y[te])
            assert np.array_equal(b['residual_w_um'],(b['prediction_w_m']-y[te])*1e6)
            for c,value in independent(y[te],b['prediction_w_m']).items(): close(row[c],value)
            count+=1
    fresh=load_prediction('fresh_mlp'); fm=json.loads((BASE/'results/reproduction/fresh_mlp_comparison.json').read_text())
    for c,value in independent(fresh['truth_w_m'],fresh['prediction_w_m']).items(): close(fm[c],value)
    close(fm['max_prediction_difference_um'],np.max(np.abs(fresh['prediction_w_m']-load_prediction('mlp')['prediction_w_m']))*1e6)
    count+=1
    vscores=pd.read_csv(BASE/'results/hyperparameter_search/validation_scores.csv')
    val=np.load(BASE/'results/hyperparameter_search/training_only_selection_indices.npz')['validation_indices']
    for _,row in vscores.iterrows():
        b=np.load(BASE/f'results/hyperparameter_search/validation_predictions/{row.model}_{int(row.candidate)}_predictions.npz')
        assert np.array_equal(b['row_index'],val); assert np.array_equal(b['truth_w_m'],y[val]); assert not set(val)&set(te)
        for c,v in independent(b['truth_w_m'],b['prediction_w_m']).items(): close(row[c],v)
        count+=1
    checks.append('All 19 candidate-selection validation metric sets independently recomputed from saved configuration predictions; no evaluation rows present')
    for category in ['noise_robustness','systematic_bias']:
        folder=BASE/'results'/category
        all_rows=[]
        for info_path in sorted(folder.glob('*.json')):
            info=json.loads(info_path.read_text())
            if not ('case' in info and 'metrics' in info): continue
            key=info_path.stem; case=info['case']; b=np.load(folder/f'{key}_predictions.npz'); cases+=1
            assert np.array_equal(b['truth_w_m'],y[te]); assert np.array_equal(b['row_index'],te); assert np.array_equal(b['sample_id'],ids)
            rng=np.random.default_rng(np.random.SeedSequence([159200,case['realization']]))
            z=rng.normal(size=X[te].shape)
            deg=np.deg2rad(case['angle_deg']); off=case['bias_um']*1e-6*np.tile([np.cos(deg),np.sin(deg)],3)
            observed=X[te]+off+case['sigma_um']*1e-6*z
            assert np.allclose(observed,b['measured_input_m'],rtol=0,atol=2e-18)
            assert np.array_equal(ordered(b['measured_input_m']),b['ordered_input_m'])
            for j,n in enumerate(NAMES):
                p=b['prediction_w_m'][j]; values=independent(y[te],p)
                assert info['metrics'][j]['model']==n
                for c,value in values.items(): close(info['metrics'][j][c],value)
                assert np.array_equal(b['residual_w_um'][j],(p-y[te])*1e6)
                all_rows.append(info['metrics'][j])
                count+=1
        raw=pd.DataFrame(all_rows); summ=pd.read_csv(folder/'summary.csv')
        for _,row in summ.iterrows():
            g=raw[(raw.model==row.model)&(raw.kind==row.kind)&(raw.sigma_um==row.sigma_um)&(raw.bias_um==row.bias_um)&(raw.angle_deg==row.angle_deg)]
            assert len(g)==row.realizations
            for c in independent(y[te],y[te]):
                close(row[c+'_mean'],g[c].mean()); close(row[c+'_sd'],g[c].std(ddof=1) if len(g)>1 else 0.)
    assert cases==153, f'Expected 81 Gaussian + 32 bias + 40 combined cases, got {cases}'
    checks.append('All 153 measurement-perturbation cases have correct generated inputs, IDs, truths, residuals and independently recalculated metrics for all 4 models')
    curve=pd.read_csv(BASE/'results/learning_curves/realizations.csv')
    assert len(curve)==18
    for _,row in curve.iterrows():
        b=load_prediction(row['name'],'learning_curves')
        for c,v in independent(b['truth_w_m'],b['prediction_w_m']).items(): close(row[c],v)
        ix=np.load(BASE/f'results/learning_curves/{row["name"]}_indices.npz')['training_indices']
        assert len(ix)==row.training_size and len(set(ix))==len(ix) and not set(ix)&set(te)
        count+=1
    checks.append('All 18 learning fits verified against saved predictions and disjoint training indices')
    components=pd.read_csv(BASE/'results/component_metrics/metrics.csv')
    for n in NAMES:
        b=load_prediction(n); yt=-b['truth_w_m'][:,[4,5,0,1,6,7,2,3]]; pr=-b['prediction_w_m'][:,[4,5,0,1,6,7,2,3]]
        r=(pr-yt)*1e6; rr=r2_score(yt,pr,multioutput='raw_values')
        for i,c in enumerate(FCOLS):
            row=components[(components.model==n)&(components.component==c)].iloc[0]
            for field,value in [('mae_um',np.abs(r[:,i]).mean()),('rmse_um',np.sqrt((r[:,i]**2).mean())),('r2',rr[i]),
                ('mean_signed_residual_um',r[:,i].mean()),('residual_sd_um',r[:,i].std(ddof=1)),('median_absolute_error_um',np.median(np.abs(r[:,i]))),('p95_absolute_error_um',np.percentile(np.abs(r[:,i]),95))]: close(row[field],value)
    checks.append('All 32 physical FEM component rows independently recomputed, including sign, permutation and R²')
    direct=pd.read_csv(BASE/'results/component_metrics/directional_metrics.csv')
    ds=np.load(BASE/'results/component_metrics/directional_bootstrap_samples.npz')['metrics']
    comparisons=pd.read_csv(BASE/'results/component_metrics/directional_paired_comparisons.csv')
    for j,n in enumerate(NAMES):
        r=load_prediction(n)['residual_w_um']
        for i,direction in enumerate(['x','y']):
            v=r[:,i::2]; row=direct[(direct.model==n)&(direct.direction==direction)].iloc[0]
            close(row.coordinate_mae_um,np.abs(v).mean()); close(row.coordinate_rmse_um,np.sqrt((v*v).mean()))
        for k,c in enumerate(MAIN_METRICS[:2]):
            row=comparisons[(comparisons.model==n)&(comparisons.metric==c)].iloc[0]
            lo,hi=np.quantile(ds[:,2*j+1,k]-ds[:,2*j,k],[.025,.975]); close(row.ci_low,lo); close(row.ci_high,hi)
    checks.append('Directional x/y point errors and paired configuration-bootstrap interval quantiles verified')
    sep=pd.read_csv(BASE/'results/applicability_domain/separation_metrics.csv')
    for n in NAMES:
        h=sep[sep.model==n]; assert h.n_configurations.sum()==10395
        met=independent(y[te],load_prediction(n)['prediction_w_m'])
        close(np.nansum(h.n_configurations*h.coordinate_mae_um)/10395,met['coordinate_mae_um'])
        close(np.sqrt(np.nansum(h.n_configurations*h.coordinate_rmse_um**2)/10395),met['coordinate_rmse_um'])
    checks.append('Separation-bin counts, weighted MAE and weighted MSE reconcile with the full evaluation partition')
    for kind in ['bootstrap','hyperparameter_search']:
        names=NAMES
        bundles=[load_prediction(n,kind) if kind=='hyperparameter_search' and n!='training_mean' else load_prediction(n) for n in names]
        losses=np.stack([config_losses(b['truth_w_m'],b['prediction_w_m']) for b in bundles],axis=1)
        expected=bootstrap_losses(losses,100,159168)
        full=np.load(BASE/f'results/{kind}/paired_bootstrap_samples.npz')['metrics']
        assert full.shape==(10000,4,3); assert np.array_equal(expected,full[:100])
        ci=pd.read_csv(BASE/f'results/{kind}/confidence_intervals.csv')
        comparisons=pd.read_csv(BASE/f'results/{kind}/paired_comparisons.csv')
        for j,n in enumerate(names):
            for k,c in enumerate(MAIN_METRICS):
                r=ci[(ci.model==n)&(ci.metric==c)].iloc[0]; lo,hi=np.quantile(full[:,j,k],[.025,.975]); close(r.ci_low,lo); close(r.ci_high,hi)
                if n!='mlp':
                    comparator=('optimized_'+n) if kind=='hyperparameter_search' and n!='training_mean' else n
                    row=comparisons[(comparisons.model_b==comparator)&(comparisons.metric==c)].iloc[0]
                    lo,hi=np.quantile(full[:,2,k]-full[:,j,k],[.025,.975]); close(row.ci_low,lo); close(row.ci_high,hi)
                    assert bool(row.excludes_zero)==bool(lo>0 or hi<0)
    checks.append('Original and optimized bootstrap first 100 draws reproduced exactly; all 95% CI quantiles verified')
    summary=dict(status='passed',independent_prediction_metric_sets=count,perturbation_cases=cases,
        original_files_checked=len(original_manifest),elapsed_seconds=time.perf_counter()-start,checks=checks,
        note='Full numerical array/metric verification. Visual inspection is separately recorded in environment/visual_inspection.md.')
    json_out(BASE/'environment/numerical_verification.json',summary); log(f'Numerical verification passed: {count} prediction metric sets')

if __name__=='__main__': verify()
