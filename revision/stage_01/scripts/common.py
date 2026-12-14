"""Stage 1 units, configuration-level metrics and resumable I/O.

All model inference uses metres and native W order. Analysis uses micrometres;
physical FEM components follow F = -[W3,W1,W4,W2]. No clipping is applied.
"""
from __future__ import annotations
import os
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
import sys, json, time, hashlib
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / 'revision/stage_01'
sys.path.insert(0, str(ROOT / 'src'))
import numpy as np
import pandas as pd
import joblib
from threadpoolctl import threadpool_limits
threadpool_limits(limits=1)
from sklearn.model_selection import train_test_split
from rf_trap_forward.inverse_training import INPUT_COLUMNS, TARGET_COLUMNS, build_baseline_estimators
from rf_trap_forward.dataset import sort_points_by_polar_angle

DATA = ROOT / 'validation_results/generated_dataset_merged_51974/synthetic_clean_ml.csv'
MODEL = ROOT / 'validation_results/inverse_model_merged_51974/mlp.joblib'
NAMES = ['ridge','random_forest','mlp','training_mean']
FCOLS = [f'F{i}{c}' for i in range(1,5) for c in ('x','y')]
MAIN_METRICS = ['coordinate_mae_um','coordinate_rmse_um','mean_position_error_um']

def log(message):
    line = f'{time.strftime("%Y-%m-%dT%H:%M:%S%z")} {message}'
    print(line, flush=True)
    if not os.environ.get('STAGE01_POST_COMMIT'):
        (BASE/'logs').mkdir(exist_ok=True)
        with (BASE/'logs/progress.log').open('a',encoding='utf-8') as f: f.write(line+'\n')

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1048576), b''): h.update(b)
    return h.hexdigest()

def json_out(path, obj):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(obj,indent=2,default=lambda x:x.item() if isinstance(x,np.generic) else str(x))+'\n',encoding='utf-8')
    tmp.replace(path)

def csv_out(path, rows):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(rows).to_csv(path,index=False,float_format='%.12g')

def npz_out(path, **arrays):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp.npz'); np.savez_compressed(tmp,**arrays); tmp.replace(path)

def load_data():
    d=pd.read_csv(DATA, float_precision='round_trip')
    X=d[list(INPUT_COLUMNS)].to_numpy(); y=d[list(TARGET_COLUMNS)].to_numpy()
    tr,te=train_test_split(np.arange(len(d)),test_size=.2,random_state=42)
    assert len(d)==51974 and len(tr)==41579 and len(te)==10395
    assert d.sample_id.is_unique and np.isfinite(X).all() and np.isfinite(y).all()
    assert (d.status=='clean').all()
    return d,X,y,tr,te

def fem(values):
    v=np.asarray(values)
    return -v.reshape(*v.shape[:-1],4,2)[...,[2,0,3,1],:].reshape(v.shape)

def ordered(X):
    X=np.asarray(X)
    return sort_points_by_polar_angle(X.reshape(-1,3,2)).reshape(X.shape)

def separation(X):
    p=np.asarray(X).reshape(-1,3,2)
    return np.min(np.stack([np.linalg.norm(p[:,i]-p[:,j],axis=1) for i,j in [(0,1),(0,2),(1,2)]],axis=1),axis=1)

def residual_um(y,p):
    y=np.asarray(y); p=np.asarray(p)
    if y.ndim!=2 or y.shape[1]!=8 or p.shape!=y.shape or len(y)==0: raise ValueError('Expected nonempty matching (N,8) arrays')
    if not (np.isfinite(y).all() and np.isfinite(p).all()): raise ValueError('Nonfinite values')
    return (p-y)*1e6

def metrics(y,p):
    r=residual_um(y,p); a=np.abs(r); v=np.linalg.norm(r.reshape(-1,4,2),axis=2)
    denom=np.sum((y-y.mean(0))**2,axis=0)
    r2=np.divide(np.sum((p-y)**2,axis=0),denom,out=np.full(8,np.nan),where=denom>0)
    return dict(coordinate_mae_um=a.mean(),coordinate_rmse_um=np.sqrt(np.mean(r*r)),
        max_coordinate_error_um=a.max(),p95_absolute_coordinate_error_um=np.quantile(a,.95),
        mean_position_error_um=v.mean(),median_position_error_um=np.median(v),
        p95_position_error_um=np.quantile(v,.95),max_position_error_um=v.max(),
        mean_component_r2=np.mean(1-r2))

def component_metrics(y,p,model):
    yf,pf=fem(y),fem(p); r=residual_um(yf,pf); rows=[]
    for i,c in enumerate(FCOLS):
        a=np.abs(r[:,i]); denom=np.sum((yf[:,i]-yf[:,i].mean())**2)
        rows.append(dict(model=model,component=c,mae_um=a.mean(),rmse_um=np.sqrt(np.mean(r[:,i]**2)),
            r2=1-np.sum((pf[:,i]-yf[:,i])**2)/denom,mean_signed_residual_um=r[:,i].mean(),
            residual_sd_um=r[:,i].std(ddof=1),median_absolute_error_um=np.median(a),p95_absolute_error_um=np.quantile(a,.95)))
    return rows

def config_losses(y,p):
    r=residual_um(y,p)
    return np.column_stack([np.mean(np.abs(r),axis=1),np.mean(r*r,axis=1),np.mean(np.linalg.norm(r.reshape(-1,4,2),axis=2),axis=1)])

def bootstrap_losses(losses, n_resamples=10000, seed=159168, batch=64):
    """Paired ordinary bootstrap: same configuration indices for all models.

    losses: configurations x models x (MAE,MSE,position mean). RMSE is
    sqrt(mean(configuration MSE)), never mean(configuration RMSE).
    """
    x=np.asarray(losses,float)
    if x.ndim!=3 or x.shape[2]!=3 or not len(x) or not np.isfinite(x).all(): raise ValueError('Invalid losses')
    rng=np.random.default_rng(seed); result=np.empty((n_resamples,x.shape[1],3))
    for start in range(0,n_resamples,batch):
        stop=min(start+batch,n_resamples)
        idx=rng.integers(0,len(x),size=(stop-start,len(x)))
        result[start:stop]=x[idx].mean(axis=1)
    result[:,:,1]=np.sqrt(result[:,:,1])
    return result

def estimator(name, seed=42, params=None):
    m=build_baseline_estimators(random_state=seed)[name]
    if name=='random_forest': m.set_params(n_jobs=2)
    if params: m.set_params(**params)
    return m

def save_predictions(folder,name,ids,rows,y,p,**extra):
    npz_out(Path(folder)/f'{name}_predictions.npz',sample_id=ids,row_index=rows,
        truth_w_m=y,prediction_w_m=p,residual_w_um=residual_um(y,p),**extra)

def models_original():
    folder=BASE/'results/reproduction/models'
    return {n:joblib.load(MODEL if n=='mlp' else folder/f'{n}.joblib') for n in NAMES[:3]}

def load_prediction(name,kind='reproduction'):
    return np.load(BASE/f'results/{kind}/{name}_predictions.npz')
