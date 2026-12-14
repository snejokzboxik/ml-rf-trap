"""Export existing candidate holdout predictions without refitting any model."""
from common import *

def main():
    d,X,y,tr,te=load_data(); folder=BASE/'results/hyperparameter_search'
    val=np.load(folder/'training_only_selection_indices.npz')['validation_indices']
    scores=pd.read_csv(folder/'validation_scores.csv'); checked=[]
    for _,row in scores.iterrows():
        key=f'{row.model}_{int(row.candidate)}'; path=folder/f'validation_predictions/{key}_predictions.npz'
        if path.exists(): p=np.load(path)['prediction_w_m']
        else:
            log(f'export saved candidate validation predictions: {key}')
            m=joblib.load(folder/f'candidate_models/{key}.joblib'); p=m.predict(X[val]); del m
            save_predictions(folder/'validation_predictions',key,d.sample_id.to_numpy()[val],val,y[val],p,input_m=X[val])
        values=metrics(y[val],p)
        for c,v in values.items(): assert np.isclose(row[c],v,rtol=1e-10,atol=2e-9),(key,c,row[c],v)
        checked.append(dict(model=row.model,candidate=int(row.candidate),prediction_file=str(path.relative_to(BASE)),verified=True))
    csv_out(folder/'validation_prediction_inventory.csv',checked)
    log('All 19 candidate-validation prediction exports verified against recorded selection scores')

if __name__=='__main__': main()
