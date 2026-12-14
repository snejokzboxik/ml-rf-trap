"""Publication tables, discrepancies and additional optimized-model uncertainty."""
from common import *
import shutil

def main():
    original=pd.read_csv(BASE/'results/reproduction/metrics.csv')
    submitted=pd.read_csv(ROOT/'validation_results/inverse_model_merged_51974/metrics.csv').set_index('model')
    mapping={'overall_mae_um':'coordinate_mae_um','overall_rmse_um':'coordinate_rmse_um','max_absolute_error_um':'max_coordinate_error_um',
        'mean_electrode_vector_error_um':'mean_position_error_um','max_electrode_vector_error_um':'max_position_error_um'}
    discrepancy=[]
    for _,r in original.iterrows():
        n=r.model
        if n not in submitted.index: continue
        for src,dst in mapping.items():
            target=submitted.loc[n,src]; new=r[dst]
            discrepancy.append(dict(model=n,metric=dst,original_artifact_value_um=target,reproduced_value_um=new,difference_um=new-target))
    csv_out(BASE/'results/reproduction/discrepancies.csv',discrepancy)
    directions=[]; dl=[]
    for n in NAMES:
        b=load_prediction(n); r=fem(b['residual_w_um'])
        for i,direction in enumerate(['x','y']):
            v=r[:,i::2]
            directions.append(dict(model=n,direction=direction,coordinate_mae_um=np.abs(v).mean(),coordinate_rmse_um=np.sqrt((v*v).mean())))
            dl.append(np.column_stack([np.abs(v).mean(1),(v*v).mean(1),np.zeros(len(v))]))
    ds=bootstrap_losses(np.stack(dl,axis=1),10000,159321,batch=32); dr=[]
    npz_out(BASE/'results/component_metrics/directional_bootstrap_samples.npz',metrics=ds[:,:,:2],
        groups=np.array([n+'_'+direction for n in NAMES for direction in ['x','y']]),metric_names=np.array(MAIN_METRICS[:2]))
    for j,n in enumerate(NAMES):
        for k,c in enumerate(MAIN_METRICS[:2]):
            diff=ds[:,2*j+1,k]-ds[:,2*j,k]; lo,hi=np.quantile(diff,[.025,.975])
            dr.append(dict(model=n,metric=c,y_minus_x_um=directions[2*j+1][c]-directions[2*j][c],ci_low=lo,ci_high=hi,excludes_zero=bool(lo>0 or hi<0),resamples=10000,seed=159321))
    csv_out(BASE/'results/component_metrics/directional_metrics.csv',directions)
    csv_out(BASE/'results/component_metrics/directional_paired_comparisons.csv',dr)
    for kind in ['noise_robustness','systematic_bias']:
        f=pd.read_csv(BASE/f'results/{kind}/summary.csv')
        baseline=original.set_index('model')
        for c in MAIN_METRICS:
            f[c+'_absolute_change_um']=f[c+'_mean']-f.model.map(baseline[c])
        csv_out(BASE/f'results/{kind}/summary.csv',f)
    optimized=[]
    for n in NAMES:
        b=load_prediction('training_mean') if n=='training_mean' else load_prediction(n,'hyperparameter_search')
        optimized.append(b)
    losses=np.stack([config_losses(b['truth_w_m'],b['prediction_w_m']) for b in optimized],axis=1)
    samples=bootstrap_losses(losses,10000,159168); point=losses.mean(0); point[:,1]=np.sqrt(point[:,1])
    rows=[]; ci=[]
    for j,n in enumerate(NAMES):
        for k,c in enumerate(MAIN_METRICS):
            lo,hi=np.quantile(samples[:,j,k],[.025,.975]); ci.append(dict(model=n,metric=c,estimate=point[j,k],ci_low=lo,ci_high=hi))
            if n!='mlp':
                dif=samples[:,2,k]-samples[:,j,k]; lo,hi=np.quantile(dif,[.025,.975])
                rows.append(dict(model_a='optimized_mlp',model_b='optimized_'+n if n!='training_mean' else n,metric=c,
                    difference_a_minus_b=point[2,k]-point[j,k],ci_low=lo,ci_high=hi,excludes_zero=bool(lo>0 or hi<0),
                    absolute_reduction=point[j,k]-point[2,k],relative_reduction_percent=100*(point[j,k]-point[2,k])/point[j,k]))
    folder=BASE/'results/hyperparameter_search'
    csv_out(folder/'paired_comparisons.csv',rows); csv_out(folder/'confidence_intervals.csv',ci)
    npz_out(folder/'paired_bootstrap_samples.npz',metrics=samples,model_names=np.array(NAMES),metric_names=np.array(MAIN_METRICS))
    # Tables are copies of numerical analysis outputs, never hand-entered values.
    sources={'reproduction':'reproduction/metrics.csv','bootstrap_ci':'bootstrap/confidence_intervals.csv',
        'bootstrap_comparisons':'bootstrap/paired_comparisons.csv','component_performance':'component_metrics/metrics.csv',
        'physical_error_context':'component_metrics/normalized_errors.csv','optimized_metrics':'hyperparameter_search/evaluation_metrics.csv',
        'optimized_comparisons':'hyperparameter_search/paired_comparisons.csv','learning_curve':'learning_curves/summary.csv',
        'noise_degradation':'noise_robustness/summary.csv','bias_degradation':'systematic_bias/summary.csv',
        'separation_performance':'applicability_domain/separation_metrics.csv'}
    for dest,source in sources.items():
        if (BASE/'results'/source).exists(): shutil.copyfile(BASE/'results'/source,BASE/'tables'/f'{dest}.csv')
        else: log(f'publication table deferred until upstream experiment completes: {source}')
    if not (BASE/'results/learning_curves/summary.csv').exists():
        log('postprocessing: optimized bootstrap complete; learning summaries await all 18 fits')
        return
    d=pd.read_csv(BASE/'results/learning_curves/summary.csv').sort_values('training_size')
    pairs=[]
    for (_,a),(_,b) in zip(d.iloc[:-1].iterrows(),d.iloc[1:].iterrows()):
        pairs.append(dict(from_training=int(a.training_size),to_training=int(b.training_size),
            mae_reduction_um=a.coordinate_mae_um_mean-b.coordinate_mae_um_mean,
            relative_mae_reduction_percent=100*(a.coordinate_mae_um_mean-b.coordinate_mae_um_mean)/a.coordinate_mae_um_mean))
    csv_out(BASE/'results/learning_curves/incremental_improvement.csv',pairs)
    log('postprocessing: optimized bootstrap and publication tables complete')

if __name__=='__main__': main()
