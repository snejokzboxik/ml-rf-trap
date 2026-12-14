"""Audit the archived results without solving fields or fitting models."""
import argparse
import hashlib
import json
from pathlib import Path
import sqlite3

import numpy as np
import pandas as pd

args = argparse.ArgumentParser()
args.add_argument('--join', action='store_true', help='Restore large RF files')
args.add_argument('--plots', action='store_true')
args.add_argument('--predict', action='store_true', help='Trusted joblib only, Stage 1 environment')
opt = args.parse_args()
out = Path('local_outputs')
out.mkdir(exist_ok=True)
v = Path('validation_results')
s1, s2, s3 = (Path(f'revision/stage_0{i}') for i in range(1, 4))
rep = s1 / 'results/reproduction'
base = v / 'inverse_model_merged_51974'
d = pd.read_csv(v / 'generated_dataset_merged_51974/synthetic_clean_ml.csv')
sp = pd.read_csv(rep / 'split_indices.csv')
assert len(d) == len(sp) == d.sample_id.nunique() == 51974
assert sorted(sp.row_index) == list(range(len(d)))
assert np.array_equal(d.sample_id.values[sp.row_index], sp.sample_id)
assert sp.partition.value_counts().to_dict() == {'train':41579,'evaluation':10395}
te = sp[sp.partition == 'evaluation']
assert np.array_equal(te.row_index, np.random.RandomState(42).permutation(len(d))[:10395])
ext = pd.read_csv(s3 / 'datasets/extended_observables_5000.csv')
sel = pd.read_csv(s3 / 'configs/selected_5000.csv')
assert ext.split.value_counts().to_dict() == {'train':4000,'test':1000}
assert ext.sample_id.nunique() == 5000
pd.testing.assert_frame_equal(sel, ext[sel.columns])
assert np.array_equal(ext.split == 'test', ext.sample_id.isin(te.sample_id))
assert np.array_equal(d.sample_id.values[sel.original_row_index], sel.sample_id)
print('Rows and splits verified. Stage 3 means (seconds)')
print(ext.filter(regex='^t_').mean())
w = [f'w{i}_d{a}_m' for i in range(1,5) for a in 'xy']
x = [f'min{i}_{a}_m' for i in range(1,4) for a in 'xy']
ref = pd.read_csv(base / 'metrics.csv').set_index('model')
rows = []
for m in ['ridge','random_forest','mlp']:
    p = np.load(rep / (m + '_predictions.npz'))
    assert np.array_equal(te.sample_id, p['sample_id'])
    y, pred = p['truth_w_m'], p['prediction_w_m']
    np.testing.assert_allclose(y, d.loc[te.row_index,w], atol=1e-15, rtol=0)
    err = (pred-y)*1e6
    pos = np.linalg.norm(err.reshape(-1,4,2),axis=2)
    rows.append([m,abs(err).mean(),np.sqrt((err**2).mean()),abs(err).max(),pos.mean()])
    np.testing.assert_allclose(rows[-1][1:],ref.loc[m].values[2:6],atol=1e-6,rtol=0)
t3 = pd.DataFrame(rows,columns=['model','MAE_um','RMSE_um','max_abs_um','mean_position_um'])
print(t3)
t3.to_csv(out/'table3.csv',index=False)
if opt.predict:
    import sklearn
    import joblib
    assert sklearn.__version__ == '1.9.0'
    model = joblib.load(base/'mlp.joblib')
    np.testing.assert_allclose(model.predict(d.loc[te.row_index,x].values),pred,atol=1e-12,rtol=0)

def database(path):
    db = sqlite3.connect(path.resolve().as_uri()+'?immutable=1',uri=True)
    assert db.execute('pragma integrity_check').fetchone() == ('ok',)
    return db

db = database(s2/'checkpoints/stage02.sqlite')
exp = 'exp_f_repro_test_split_first_100_2ad37a6_hist'
cases = {int(i):json.loads(r) for i,r in db.execute(
    "select config_id,result_json from tasks where experiment_id=? and state='completed'",(exp,))}
ids = json.loads((s2/'configs/exp_f_repro_100_candidates.json').read_text())['test_split_first_100']
assert ids == te.sample_id.tolist()[:100] and set(ids)==set(cases)
data = []
for i in ids:
    r = cases[i]
    assert r['status']=='accepted' and len(r['in_phase']['minima_m'])==3
    a = r['match_vs_true']
    data.append([i,*a['distances_um'],a['mean_um'],a['max_um']])
cases_df = pd.DataFrame(data, columns=['sample_id','match1_um','match2_um','match3_um','mean_um','max_um'])
cases_df.to_csv(out/'forward100.csv',index=False)
e = cases_df.iloc[:,1:4].values.ravel()
stats = [e.mean(),np.median(e),np.percentile(e,95),e.max()]
target = json.loads((s2/'results/forward_consistency/repro_100_summary.json').read_text())['manuscript_reported']
np.testing.assert_allclose(stats,[target[k] for k in ('mean_um','median_um','p95_um','max_um')],rtol=0,atol=0.00000051)
pd.DataFrame([[100,len(cases),*stats]],columns=['checked','accepted','mean_um','median_um','p95_um','max_um']).to_csv(out/'table4.csv',index=False)
print('Table 4',stats)
for name in [exp,'exp_f_forward_1000_h0500','exp_f_forward_1000']:
    records = pd.DataFrame([json.loads(r) for r, in db.execute('select result_json from tasks where experiment_id=?',(name,))])
    print(name,len(records),records[['t_total_s','t_minima_s','t_solve_s']].mean().to_dict())
assert database(s3/'checkpoints/stage03_fem.sqlite').execute("select count(*) from tasks where state='completed'").fetchone()==(5000,)
ml = database(s3/'checkpoints/stage03_ml.sqlite')
runs = ml.execute("select pred_path,model_path from ml_runs where status='completed'").fetchall()
assert len(runs)==142 and sum(bool(m) for _,m in runs)==42
hashes = json.loads(Path('reproducibility/forests.json').read_text())
for path,model in runs:
    assert Path(path).is_file(),path
    if not model:
        continue
    f = Path(model)
    if 'random_forest' in model:
        payload = b''.join(Path(model+'.part'+str(j)).read_bytes() for j in range(3))
        assert hashlib.sha256(payload).hexdigest()==hashes[f.name]
        if opt.join and not f.exists():
            with f.open('xb') as dest:
                dest.write(payload)
        if f.exists():
            assert f.read_bytes()==payload
    else:
        assert f.is_file(),model
print('Stage 3 checkpoints and artifact paths verified')
if opt.plots:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.prop_cycle':plt.cycler(color=['#17627d','#ce612c'])})

    def save(n, fig, axes, labels):
        for i,(ax,(xl,yl)) in enumerate(zip(axes.flat,labels)):
            ax.set(xlabel=xl,ylabel=yl)
            ax.set_title('('+chr(97+i)+')',loc='left',weight='bold')
        fig.savefig(out/f'fig{n}.png',dpi=180)
        plt.close(fig)

    fig,ax = plt.subplots(1,3,figsize=(12,3.8),layout='constrained')
    ax[0].hist(d[w].values.ravel()*1e6,bins=50)
    xy = d[x].values.reshape(-1,2)*1e3
    fig.colorbar(ax[1].hist2d(*xy.T,bins=90,cmap='magma')[3],ax=ax[1],label='Count')
    ax[1].set_aspect('equal')
    ax[2].hist(d.min_pairwise_distance_m*1e3,bins=55)
    ax[2].axvline(.15,color='#ce612c',ls='--')
    save(3,fig,ax,[('Displacement (µm)','Components'),('x (mm)','y (mm)'),('Minimum separation (mm)','Configurations')])
    fig,ax = plt.subplots(2,2,figsize=(9,7),layout='constrained')
    a,b,c,h = ax.flat
    t3.set_index('model').iloc[:,:2].rename(columns={'MAE_um':'MAE','RMSE_um':'RMSE'}).plot.bar(ax=a,rot=0)
    b.hexbin(y.ravel()*1e6,pred.ravel()*1e6,gridsize=70,bins='log',cmap='viridis',mincnt=1)
    b.plot([-500,500],[-500,500],'k--')
    c.plot(np.sort(pos.ravel()),np.arange(1,pos.size+1)/pos.size)
    h.bar(['F1','F2','F3','F4'],abs(err).reshape(-1,4,2).mean(axis=(0,2))[[2,0,3,1]])
    save(4,fig,ax,[('Model','Coordinate error (µm)'),('True (µm)','Predicted (µm)'),('Position error (µm)','Cumulative fraction'),('Electrode','Coordinate MAE (µm)')])
    lc = pd.read_csv(v/'learning_curve_merged_29995/learning_curve_metrics.csv')
    fig,ax = plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
    for k in ['mae','rmse']:
        ax[0].plot(lc.train_rows,lc['overall_'+k+'_um'],'o-',label=k.upper())
    ax[0].legend()
    ax[1].plot(lc.train_rows,lc.max_absolute_error_um,'o-')
    save(5,fig,ax,[('Outer training count',l) for l in ['Coordinate error (µm)','Maximum absolute error (µm)']])
