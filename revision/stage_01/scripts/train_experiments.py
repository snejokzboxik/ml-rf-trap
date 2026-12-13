"""Experiments A, D and E; sequential model fits with per-fit checkpoints."""
from common import *
import argparse, platform, subprocess, warnings
from sklearn.dummy import DummyRegressor

def fit_saved(name,m,X,y,path):
    meta=path.with_suffix('.json')
    if path.exists() and meta.exists(): return joblib.load(path),json.loads(meta.read_text())
    log(f'fit start {name}, n={len(X)}')
    t=time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always'); m.fit(X,y)
    info=dict(name=name,fit_seconds=time.perf_counter()-t,n_training=len(X),warnings=[str(w.message) for w in caught])
    inner=m.regressor_.named_steps['regressor'] if hasattr(m,'regressor_') else m
    if hasattr(inner,'coefs_'): info.update(epochs=inner.n_iter_,trainable_parameters=sum(v.size for v in inner.coefs_+inner.intercepts_),loss=inner.loss_,best_validation_r2=inner.best_validation_score_)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp'); joblib.dump(m,tmp,compress=3); tmp.replace(path); json_out(meta,info)
    log(f'fit done {name}: {info["fit_seconds"]:.2f} s')
    return m,info

def predict_time(m,X):
    m.predict(X[:100]); t=time.perf_counter(); p=m.predict(X)
    return p,time.perf_counter()-t

def reproduction():
    d,X,y,tr,te=load_data(); folder=BASE/'results/reproduction'; folder.mkdir(parents=True,exist_ok=True)
    csv_out(folder/'split_indices.csv',dict(row_index=np.r_[tr,te],sample_id=d.sample_id.to_numpy()[np.r_[tr,te]],partition=['train']*len(tr)+['evaluation']*len(te)))
    rows=[]
    for n in NAMES:
        if n=='mlp': m=joblib.load(MODEL); info=dict(fit_seconds=np.nan,source='original saved model')
        else:
            m=DummyRegressor(strategy='mean') if n=='training_mean' else estimator(n)
            m,info=fit_saved(n,m,X[tr],y[tr],folder/f'models/{n}.joblib')
        p,seconds=predict_time(m,X[te]); met=metrics(y[te],p)
        rows.append(dict(model=n,**met,**info,inference_seconds=seconds,inference_us_per_configuration=seconds/len(te)*1e6))
        save_predictions(folder,n,d.sample_id.to_numpy()[te],te,y[te],p,input_m=X[te])
        log(f'A {n}: MAE={met["coordinate_mae_um"]:.9f}, RMSE={met["coordinate_rmse_um"]:.9f}')
        del m
    csv_out(folder/'metrics.csv',rows)
    # Fresh fitting is a separate reproducibility diagnostic, never a replacement
    # for the saved manuscript estimator in the primary conditional analysis.
    m,info=fit_saved('fresh_mlp',estimator('mlp'),X[tr],y[tr],folder/'models/fresh_mlp.joblib')
    p,seconds=predict_time(m,X[te]); save_predictions(folder,'fresh_mlp',d.sample_id.to_numpy()[te],te,y[te],p)
    saved=load_prediction('mlp')['prediction_w_m']
    json_out(folder/'fresh_mlp_comparison.json',dict(**info,**metrics(y[te],p),max_prediction_difference_um=float(np.max(np.abs(saved-p))*1e6),inference_seconds=seconds))

def candidates():
    r=[dict(alpha=a) for a in [.0001,.001,.01,.1,1,10,100]]
    rf=[dict(n_estimators=300,max_depth=None,min_samples_leaf=1,max_features=1.),
        dict(n_estimators=100,max_depth=None,min_samples_leaf=1,max_features=1.),
        dict(n_estimators=500,max_depth=None,min_samples_leaf=1,max_features=1.),
        dict(n_estimators=300,max_depth=24,min_samples_leaf=2,max_features=1.),
        dict(n_estimators=300,max_depth=None,min_samples_leaf=2,max_features=.75),
        dict(n_estimators=300,max_depth=16,min_samples_leaf=5,max_features=.75)]
    # Prefixes name nested estimators in the original standardization pipeline.
    ridge=[{'regressor__regressor__alpha':p['alpha']} for p in r]
    combos=[((128,64),.0001,.001,32),((128,64),.001,.001,128),((64,64),.0001,.001,64),
        ((256,128),.0001,.001,128),((128,128,64),.001,.0005,128),((128,64),.01,.003,64)]
    mlp=[{'regressor__regressor__'+k:v for k,v in zip(['hidden_layer_sizes','alpha','learning_rate_init','batch_size'],c)} for c in combos]
    return dict(ridge=ridge,random_forest=rf,mlp=mlp)

def optimize():
    d,X,y,tr,te=load_data(); folder=BASE/'results/hyperparameter_search'; folder.mkdir(parents=True,exist_ok=True)
    fit,val=train_test_split(tr,test_size=.2,random_state=159169)
    npz_out(folder/'training_only_selection_indices.npz',fit_indices=fit,validation_indices=val)
    cs=candidates(); json_out(BASE/'configs/search_candidates.json',cs)
    rows=[]; best={}
    for name,ps in cs.items():
        for i,params in enumerate(ps):
            path=folder/f'candidate_models/{name}_{i}.joblib'
            m,info=fit_saved(f'search_{name}_{i}',estimator(name,params=params),X[fit],y[fit],path)
            vp=m.predict(X[val]); met=metrics(y[val],vp); row=dict(model=name,candidate=i,params=json.dumps(params),**met,**info)
            save_predictions(folder/'validation_predictions',f'{name}_{i}',d.sample_id.to_numpy()[val],val,y[val],vp,input_m=X[val])
            rows.append(row); csv_out(folder/'validation_scores.csv',rows); del m
        eligible=[r for r in rows if r['model']==name]
        best[name]=min(eligible,key=lambda r:r['coordinate_mae_um'])
        log(f'D selection {name}: candidate={best[name]["candidate"]}, validation MAE={best[name]["coordinate_mae_um"]:.5f}')
    # Freeze decisions before making any evaluation prediction.
    json_out(folder/'selected_parameters.json',best)
    out=[]
    for name in cs:
        p=cs[name][best[name]['candidate']]
        m,info=fit_saved(f'optimized_{name}',estimator(name,params=p),X[tr],y[tr],folder/f'models/{name}.joblib')
        pred,sec=predict_time(m,X[te]); out.append(dict(model=name,params=json.dumps(p),**metrics(y[te],pred),**info,inference_seconds=sec,inference_us_per_configuration=sec/len(te)*1e6))
        save_predictions(folder,name,d.sample_id.to_numpy()[te],te,y[te],pred); del m
    csv_out(folder/'evaluation_metrics.csv',out)

def learning():
    d,X,y,tr,te=load_data(); folder=BASE/'results/learning_curves'; folder.mkdir(parents=True,exist_ok=True)
    rows=[]
    for seed in [159180,159181,159182]:
        order=np.random.default_rng(seed).permutation(tr)
        for n in [800,4000,8000,16000,23996,41579]:
            key=f'mlp_n{n}_s{seed}'; out=folder/f'{key}.json'
            if out.exists(): rows.append(json.loads(out.read_text())); continue
            idx=order[:n]; npz_out(folder/f'{key}_indices.npz',training_indices=idx)
            m,info=fit_saved(key,estimator('mlp',seed=seed),X[idx],y[idx],folder/f'models/{key}.joblib')
            p,sec=predict_time(m,X[te]); met=metrics(y[te],p)
            save_predictions(folder,key,d.sample_id.to_numpy()[te],te,y[te],p)
            row=dict(training_size=n,seed=seed,**met,**info,inference_seconds=sec)
            json_out(out,row); rows.append(row); csv_out(folder/'realizations.csv',rows)
            log(f'E n={n}, seed={seed}, MAE={met["coordinate_mae_um"]:.5f}'); del m
    frame=pd.DataFrame(rows); summary=[]
    for n,g in frame.groupby('training_size'):
        row=dict(training_size=n,realizations=len(g))
        for c in ['coordinate_mae_um','coordinate_rmse_um','max_coordinate_error_um','fit_seconds']:
            row[c+'_mean']=g[c].mean(); row[c+'_sd']=g[c].std(ddof=1)
        row['max_coordinate_error_um_worst']=g.max_coordinate_error_um.max(); summary.append(row)
    csv_out(folder/'summary.csv',summary)

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('experiment',choices=['A','D','E','all']); args=p.parse_args()
    for k,fn in [('A',reproduction),('D',optimize),('E',learning)]:
        if args.experiment in (k,'all'): fn()
