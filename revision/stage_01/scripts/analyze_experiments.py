"""B/C/F/G/H and a diagnostic of angular ordering; no FEM calls."""
from common import *
import argparse
from scipy.stats import spearmanr

def bootstrap():
    folder=BASE/'results/bootstrap'; bundle=[load_prediction(n) for n in NAMES]
    y=bundle[0]['truth_w_m']; losses=np.stack([config_losses(y,b['prediction_w_m']) for b in bundle],axis=1)
    path=folder/'paired_bootstrap_samples.npz'
    if path.exists(): samples=np.load(path)['metrics']
    else:
        log('B starting 10000 paired configuration bootstrap resamples')
        samples=bootstrap_losses(losses); npz_out(path,metrics=samples,model_names=np.array(NAMES),metric_names=np.array(MAIN_METRICS))
    point=losses.mean(0); point[:,1]=np.sqrt(point[:,1]); rows=[]; comparisons=[]
    for j,n in enumerate(NAMES):
        for k,c in enumerate(MAIN_METRICS):
            lo,hi=np.quantile(samples[:,j,k],[.025,.975])
            rows.append(dict(model=n,metric=c,estimate=point[j,k],ci_low=lo,ci_high=hi,n_configurations=len(y),resamples=10000,seed=159168))
    for j,n in enumerate(NAMES):
        if n=='mlp': continue
        for k,c in enumerate(MAIN_METRICS):
            # Signed MLP minus comparator and positive reductions are explicit.
            dif=samples[:,2,k]-samples[:,j,k]; red=-dif; rel=100*red/samples[:,j,k]
            lo,hi=np.quantile(dif,[.025,.975]); rlo,rhi=np.quantile(rel,[.025,.975])
            comparisons.append(dict(model_a='mlp',model_b=n,metric=c,difference_a_minus_b=point[2,k]-point[j,k],
                ci_low=lo,ci_high=hi,excludes_zero=bool(lo>0 or hi<0),absolute_reduction=point[j,k]-point[2,k],
                relative_reduction_percent=100*(point[j,k]-point[2,k])/point[j,k],relative_ci_low=rlo,relative_ci_high=rhi))
    csv_out(folder/'confidence_intervals.csv',rows); csv_out(folder/'paired_comparisons.csv',comparisons)
    log('B complete')

def components():
    d,X,y,tr,te=load_data(); rows=[]; scales=[]; electrodes=[]
    for n in NAMES:
        b=load_prediction(n); p=b['prediction_w_m']; rows.extend(component_metrics(y[te],p,n))
        r=residual_um(fem(y[te]),fem(p)); v=np.linalg.norm(r.reshape(-1,4,2),axis=2)
        for j in range(4): electrodes.append(dict(model=n,electrode=f'F{j+1}',coordinate_mae_um=np.abs(r[:,2*j:2*j+2]).mean(),mean_position_error_um=v[:,j].mean()))
    p=load_prediction('mlp')['prediction_w_m']; met=metrics(y[te],p)
    empirical=float((y*1e6).std(ddof=1))
    for c in MAIN_METRICS+['max_coordinate_error_um','p95_position_error_um','max_position_error_um']:
        for label,den in [('r0',11480.),('uniform_coordinate_sd',1000/np.sqrt(12)),('accepted_pooled_coordinate_sd',empirical)]:
            scales.append(dict(metric=c,value_um=met[c],reference=label,reference_um=den,ratio=met[c]/den,percent=met[c]/den*100))
    csv_out(BASE/'results/component_metrics/metrics.csv',rows)
    csv_out(BASE/'results/component_metrics/electrode_metrics.csv',electrodes)
    csv_out(BASE/'results/component_metrics/normalized_errors.csv',scales)
    log('C complete')

def perturb_case(folder,key,Xobs,y,ids,te,models,case):
    info_path=folder/f'{key}.json'; predpath=folder/f'{key}_predictions.npz'
    if info_path.exists() and predpath.exists(): return json.loads(info_path.read_text())
    t=time.perf_counter(); Xordered=ordered(Xobs); changed=np.any(Xordered!=Xobs,axis=1)
    ps={}; rows=[]; cr=[]
    for n in NAMES:
        if n=='training_mean': p=models[n].predict(Xordered)
        else: p=models[n].predict(Xordered)
        ps[n]=p
        met=metrics(y,p); base=metrics(y,load_prediction(n)['prediction_w_m'])
        row=dict(model=n,**case,**met,reordered_configurations=int(changed.sum()))
        for c in MAIN_METRICS: row[c+'_degradation_percent']=100*(met[c]/base[c]-1)
        rows.append(row)
        cr.extend([dict(**c,**case) for c in component_metrics(y,p,n)])
    npz_out(predpath,sample_id=ids,row_index=te,measured_input_m=Xobs,ordered_input_m=Xordered,
        truth_w_m=y,model_names=np.array(NAMES),prediction_w_m=np.stack([ps[n] for n in NAMES]),
        residual_w_um=np.stack([residual_um(y,ps[n]) for n in NAMES]))
    out=dict(case=case,metrics=rows,components=cr,elapsed_seconds=time.perf_counter()-t)
    json_out(info_path,out)
    return out

def perturbations():
    d,X,y,tr,te=load_data(); ids=d.sample_id.to_numpy()[te]; yt=y[te]; Xt=X[te]
    models=models_original(); models['training_mean']=joblib.load(BASE/'results/reproduction/models/training_mean.joblib')
    for n in models:
        if hasattr(models[n],'n_jobs'): models[n].set_params(n_jobs=2)
    noise=BASE/'results/noise_robustness'; bias=BASE/'results/systematic_bias'
    nr=[]; nc=[]; br=[]; bc=[]
    for sigma in [0,5,10,25,50]:
        reps=[0] if sigma==0 else range(20)
        for rep in reps:
            # Matching rep has the same standardized noise across sigmas and models.
            rng=np.random.default_rng(np.random.SeedSequence([159200,rep])); z=rng.normal(size=Xt.shape)
            case=dict(kind='gaussian',sigma_um=sigma,bias_um=0,angle_deg=0,realization=rep,seed=159200)
            out=perturb_case(noise,f'sigma{sigma}_r{rep:02}',Xt+sigma*1e-6*z,yt,ids,te,models,case)
            nr.extend(out['metrics']); nc.extend(out['components'])
        csv_out(noise/'realizations.csv',nr); csv_out(noise/'component_realizations.csv',nc)
        log(f'F completed sigma={sigma} um')
    for mag in [5,10,25,50]:
        for deg in range(0,360,45):
            offset=mag*1e-6*np.tile([np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))],3)
            case=dict(kind='bias',sigma_um=0,bias_um=mag,angle_deg=deg,realization=0,seed=159200)
            out=perturb_case(bias,f'bias{mag}_a{deg}',Xt+offset,yt,ids,te,models,case)
            br.extend(out['metrics']); bc.extend(out['components'])
        csv_out(bias/'realizations.csv',br); csv_out(bias/'component_realizations.csv',bc)
        log(f'G completed bias magnitude={mag} um, 8 directions')
    for sigma,mag,deg in [(10,25,0),(25,25,45)]:
        offset=mag*1e-6*np.tile([np.cos(np.deg2rad(deg)),np.sin(np.deg2rad(deg))],3)
        for rep in range(20):
            rng=np.random.default_rng(np.random.SeedSequence([159200,rep])); z=rng.normal(size=Xt.shape)
            case=dict(kind='combined',sigma_um=sigma,bias_um=mag,angle_deg=deg,realization=rep,seed=159200)
            out=perturb_case(bias,f'combined_s{sigma}_b{mag}_a{deg}_r{rep:02}',Xt+offset+sigma*1e-6*z,yt,ids,te,models,case)
            br.extend(out['metrics']); bc.extend(out['components'])
        csv_out(bias/'realizations.csv',br); csv_out(bias/'component_realizations.csv',bc)
        log(f'G completed combined sigma={sigma}, bias={mag}, angle={deg}')
    for folder,rows,components_ in [(noise,nr,nc),(bias,br,bc)]:
        frame=pd.DataFrame(rows); summary=[]
        keys=['model','kind','sigma_um','bias_um','angle_deg']
        for key,g in frame.groupby(keys):
            row=dict(zip(keys,key),realizations=len(g))
            for c in list(metrics(yt,yt))+[c+'_degradation_percent' for c in MAIN_METRICS]:
                row[c+'_mean']=g[c].mean(); row[c+'_sd']=g[c].std(ddof=1) if len(g)>1 else 0.
                row[c+'_q025']=g[c].quantile(.025); row[c+'_q975']=g[c].quantile(.975)
            row['max_coordinate_error_um_worst']=g.max_coordinate_error_um.max()
            row['reordered_configurations_mean']=g.reordered_configurations.mean(); summary.append(row)
        csv_out(folder/'summary.csv',summary)
        cf=pd.DataFrame(components_); cs=[]
        for key,g in cf.groupby(keys+['component']):
            cs.append(dict(zip(keys+['component'],key),r2_mean=g.r2.mean(),r2_sd=g.r2.std(ddof=1) if len(g)>1 else 0))
        csv_out(folder/'component_r2_summary.csv',cs)
    # Prepare selected complete prediction files for Stage 2; no FEM executed.
    export=BASE/'results/noise_robustness/fem_handoff'; export.mkdir(exist_ok=True)
    for label,path in [('noise50',noise/'sigma50_r00_predictions.npz'),('bias50x',bias/'bias50_a0_predictions.npz'),('combined',bias/'combined_s25_b25_a45_r00_predictions.npz')]:
        b=np.load(path); p=b['prediction_w_m'][2]; ff=fem(p)
        f=pd.DataFrame(dict(sample_id=ids,row_index=te))
        for i,c in enumerate(INPUT_COLUMNS): f[c]=b['ordered_input_m'][:,i]
        for i,c in enumerate(TARGET_COLUMNS): f['pred_'+c]=p[:,i]; f['true_'+c]=yt[:,i]
        for i,c in enumerate(FCOLS): f['pred_'+c+'_m']=ff[:,i]
        f.to_csv(export/f'{label}_all_evaluation.csv.gz',index=False,compression='gzip')
    log('F/G complete, FEM handoff exports ready; no FEM solve requested')

def applicability():
    d,X,y,tr,te=load_data(); dist=separation(X[te])*1e3; rows=[]
    # Retain requested empty/small bins in descriptive table. No unsupported CI
    # for fewer than 30 configurations; pool only in separately labelled table.
    edges=[.15,.25,.5,1,2,4,6,np.inf]
    for j,(lo,hi) in enumerate(zip(edges[:-1],edges[1:])):
        ix=np.flatnonzero((dist>=lo)&(dist<hi)); label=f'{lo:g}-{hi:g}'
        if len(ix)>=30:
            losses=np.stack([config_losses(y[te][ix],load_prediction(n)['prediction_w_m'][ix]) for n in NAMES],axis=1)
            b=bootstrap_losses(losses,n_resamples=10000,seed=159300+j,batch=32)
        for k,n in enumerate(NAMES):
            row=dict(interval_mm=label,lower_mm=lo,upper_mm=hi,model=n,n_configurations=len(ix),fraction=len(ix)/len(te))
            if len(ix):
                p=load_prediction(n)['prediction_w_m'][ix]; row.update(metrics(y[te][ix],p))
                for l,c in enumerate(MAIN_METRICS):
                    if len(ix)>=30: row[c+'_ci_low'],row[c+'_ci_high']=np.quantile(b[:,k,l],[.025,.975])
            rows.append(row)
    csv_out(BASE/'results/applicability_domain/separation_metrics.csv',rows)
    config=pd.DataFrame(dict(sample_id=d.sample_id.to_numpy()[te],row_index=te,minimum_separation_mm=dist))
    corr=[]
    for n in NAMES:
        loss=config_losses(y[te],load_prediction(n)['prediction_w_m'])
        config[n+'_configuration_mae_um']=loss[:,0]
        r,p=spearmanr(dist,loss[:,0]); corr.append(dict(model=n,spearman_r=r,p_value=p))
    csv_out(BASE/'results/applicability_domain/configuration_errors.csv',config)
    csv_out(BASE/'results/applicability_domain/correlations.csv',corr)
    # Additional pooled sparse tail 0.15-2 mm, if it has enough observations.
    pooled=[]; ix=np.flatnonzero(dist<2)
    if len(ix)>=30:
        loss=np.stack([config_losses(y[te][ix],load_prediction(n)['prediction_w_m'][ix]) for n in NAMES],axis=1)
        b=bootstrap_losses(loss,10000,159310)
        for k,n in enumerate(NAMES):
            row=dict(model=n,interval_mm='0.15-2 (pooled)',n_configurations=len(ix),**metrics(y[te][ix],load_prediction(n)['prediction_w_m'][ix]))
            for j,c in enumerate(MAIN_METRICS): row[c+'_ci_low'],row[c+'_ci_high']=np.quantile(b[:,k,j],[.025,.975])
            pooled.append(row)
    csv_out(BASE/'results/applicability_domain/pooled_sparse_tail.csv',pooled)
    log('H complete')

def angular():
    d,X,y,tr,te=load_data(); pts=X[te].reshape(-1,3,2); angles=np.mod(np.arctan2(pts[:,:,1],pts[:,:,0]),2*np.pi)
    proximity=np.min(np.minimum(angles,2*np.pi-angles),axis=1)*180/np.pi
    rows=[]
    edges=[0,.5,1,2,5,10,20,45,180]
    for lo,hi in zip(edges[:-1],edges[1:]):
        ix=np.flatnonzero((proximity>=lo)&(proximity<hi))
        for n in NAMES[:3]:
            row=dict(model=n,lower_deg=lo,upper_deg=hi,n_configurations=len(ix))
            if len(ix): row.update(metrics(y[te][ix],load_prediction(n)['prediction_w_m'][ix]))
            rows.append(row)
    csv_out(BASE/'results/angular_ordering/proximity_metrics.csv',rows)
    csv_out(BASE/'results/angular_ordering/configuration_proximity.csv',dict(sample_id=d.sample_id.to_numpy()[te],proximity_deg=proximity))
    log('optional angular proximity diagnostic complete; no alternative representation fit yet')

if __name__=='__main__':
    a=argparse.ArgumentParser(); a.add_argument('experiment',choices=['B','C','FG','H','angular','all']); args=a.parse_args()
    for key,fn in [('B',bootstrap),('C',components),('FG',perturbations),('H',applicability),('angular',angular)]:
        if args.experiment in (key,'all'): fn()
