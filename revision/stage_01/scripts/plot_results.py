"""All scientific vector PDF figures and PNG previews, with CSV plot data."""
from common import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.colors import Normalize
import shutil

COLORS=dict(zip(NAMES,['#0072B2','#D55E00','#009E73','#666666']))
LABELS=dict(ridge='Ridge',random_forest='Random Forest',mlp='MLP',training_mean='Training mean')
MARKERS=dict(zip(NAMES,['s','^','o','D']))
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8,'axes.labelsize':9,'legend.fontsize':7,
    'xtick.labelsize':8,'ytick.labelsize':8,'axes.linewidth':.7,'lines.linewidth':1.1,'lines.markersize':4,
    'figure.facecolor':'white','axes.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'errorbar.capsize':2})
FIG=BASE/'figures'
MANIFEST=[]

def save(fig,name,data,caption):
    fig.tight_layout(pad=.8); FIG.mkdir(exist_ok=True)
    for ext in ['pdf','png']: fig.savefig(FIG/f'{name}.{ext}',dpi=220,bbox_inches='tight')
    plt.close(fig); csv_out(FIG/f'{name}.csv',data)
    MANIFEST.append(dict(name=name,pdf=f'figures/{name}.pdf',preview=f'figures/{name}.png',data=f'figures/{name}.csv',script='scripts/plot_results.py',caption=caption))

def bootstrap_plot():
    d=pd.read_csv(BASE/'results/bootstrap/confidence_intervals.csv')
    fig,axes=plt.subplots(4,3,figsize=(7.2,5.0))
    labels=['Coordinate MAE (µm)','Coordinate RMSE (µm)','Mean 2D position error (µm)']
    # Equal widths within each metric, centered on individual point estimates.
    # This resolves tight intervals that a common full-family range would hide.
    for k,(c,label,span) in enumerate(zip(MAIN_METRICS,labels,[7.,8.,11.])):
        for j,n in enumerate(NAMES):
            ax=axes[j,k]
            r=d[(d.model==n)&(d.metric==c)].iloc[0]
            ax.errorbar(r.estimate,0,xerr=[[r.estimate-r.ci_low],[r.ci_high-r.estimate]],color=COLORS[n],fmt=MARKERS[n],capsize=4)
            ax.set(yticks=[],ylim=(-.6,.6),xlim=(r.estimate-span/2,r.estimate+span/2))
            ax.spines['left'].set_visible(False); ax.grid(axis='x',alpha=.15)
            if k==0: ax.set_ylabel(LABELS[n],rotation=0,labelpad=39,va='center',ha='center',fontsize=8)
            if j==3: ax.set_xlabel(label,fontsize=8)
    save(fig,'bootstrap_confidence_intervals',d,'Original fitted models: point estimates and configuration bootstrap 95% percentile confidence intervals, 10,000 paired resamples. Panels have different centers but equal widths within each metric to resolve tight intervals; read absolute x values for model comparisons. Intervals condition on fitted models.')

def component_plots():
    d=pd.read_csv(BASE/'results/component_metrics/metrics.csv'); fig,ax=plt.subplots(figsize=(7.2,2.7))
    for n in NAMES:
        g=d[d.model==n]; ax.plot(range(8),g.r2,marker=MARKERS[n],color=COLORS[n],label=LABELS[n])
    ax.set(xticks=range(8),xticklabels=FCOLS,ylabel='$R^2$'); ax.legend(ncol=4,loc='lower center',bbox_to_anchor=(.5,1.02)); ax.grid(axis='y',alpha=.15)
    save(fig,'component_r2',d,'Physical FEM component order F=-[W3,W1,W4,W2]; held-out R² per component.')
    b=load_prediction('mlp'); r=fem(b['residual_w_um']); y=fem(b['truth_w_m'])*1e6; p=fem(b['prediction_w_m'])*1e6
    fig,axes=plt.subplots(2,4,figsize=(7.2,4),sharex=True,sharey=True); rows=[]
    bins=np.linspace(-600,600,49)
    for i,ax in enumerate(axes.flat):
        hist,edges=np.histogram(r[:,i],bins=bins)
        ax.stairs(hist,edges,color=COLORS['mlp'],fill=True,alpha=.65); ax.axvline(0,color='black',lw=.7)
        ax.text(.05,.91,FCOLS[i],transform=ax.transAxes); ax.set_xlim(-600,600)
        rows.extend(dict(component=FCOLS[i],left_um=a,right_um=b,count=int(h)) for a,b,h in zip(edges[:-1],edges[1:],hist))
    fig.supxlabel('Predicted − true displacement (µm)',fontsize=9); fig.supylabel('Configurations',fontsize=9)
    save(fig,'mlp_residual_histograms',rows,'MLP signed residuals in eight physical FEM components. Identical bins; no excluded tails.')
    fig,axes=plt.subplots(2,4,figsize=(7.2,4.2),sharex=True,sharey=True)
    rows=[]
    for i,ax in enumerate(axes.flat):
        # Full observations, vector points; no evaluation subsampling.
        ax.scatter(y[:,i],p[:,i],s=.65,alpha=.13,c=COLORS['mlp'],edgecolors='none')
        lo=min(-520,p.min()-10); hi=max(520,p.max()+10)
        ax.plot([lo,hi],[lo,hi],color='black',ls='--',lw=.7); ax.text(.05,.91,FCOLS[i],transform=ax.transAxes)
        ax.set_xlim(lo,hi); ax.set_ylim(lo,hi); ax.set_aspect('equal',adjustable='box')
        rows.extend(dict(sample_id=int(sid),component=FCOLS[i],true_um=a,predicted_um=b) for sid,a,b in zip(b['sample_id'],y[:,i],p[:,i]))
    fig.supxlabel('True displacement (µm)',fontsize=9); fig.supylabel('Predicted displacement (µm)',fontsize=9)
    save(fig,'mlp_component_parity',rows,'All 10,395 held-out configurations for each MLP component; dashed line is identity. Predictions are not clipped.')

def noise_plots():
    d=pd.read_csv(BASE/'results/noise_robustness/summary.csv')
    for c,label,filename in [('coordinate_mae_um','Coordinate MAE (µm)','noise_mae'),('coordinate_rmse_um','Coordinate RMSE (µm)','noise_rmse'),('mean_component_r2','Mean component $R^2$','noise_r2')]:
        fig,ax=plt.subplots(figsize=(3.55,2.7))
        for n in NAMES:
            g=d[d.model==n]; ax.errorbar(g.sigma_um,g[c+'_mean'],yerr=g[c+'_sd'],fmt=MARKERS[n]+'-',color=COLORS[n],label=LABELS[n])
        ax.set(xlabel='Gaussian noise σ (µm)',ylabel=label,xticks=[0,5,10,25,50]); ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.02)); ax.grid(alpha=.15)
        save(fig,filename,d,'Noise-free trained original models. Symbols: mean across 20 independent noise realizations (one unperturbed baseline); bars: sample standard deviation across realizations. Same noise supplied to every model; measured minima re-sorted.')
    c=pd.read_csv(BASE/'results/noise_robustness/component_r2_summary.csv'); g=c[c.model=='mlp']
    fig,ax=plt.subplots(figsize=(3.55,2.7))
    for i,n in enumerate(FCOLS):
        h=g[g.component==n]; ax.errorbar(h.sigma_um,h.r2_mean,yerr=h.r2_sd,fmt=['o','s','^','D'][i%4]+['-','--'][i//4],label=n,lw=.9,ms=3)
    ax.set(xlabel='Gaussian noise σ (µm)',ylabel='MLP component $R^2$',xticks=[0,5,10,25,50]); ax.legend(ncol=4,fontsize=6); ax.grid(alpha=.15)
    save(fig,'noise_mlp_component_r2',g,'Physical FEM component R²: mean and standard deviation across measurement-noise realizations.')

def bias_plots():
    d=pd.read_csv(BASE/'results/systematic_bias/summary.csv'); bias=d[d.kind=='bias']
    fig,axes=plt.subplots(1,3,figsize=(7.2,2.7),sharex=True,sharey=True)
    for ax,n in zip(axes,NAMES[:3]):
        g=bias[bias.model==n]
        for deg in range(0,360,45):
            h=g[g.angle_deg==deg]; ax.plot(h.bias_um,h.coordinate_mae_um_mean,label=f'{deg}°',marker=['o','s','^','D'][deg//45%4],ls='-' if deg<180 else '--',ms=2.8,lw=.9)
        ax.text(.04,.93,LABELS[n],transform=ax.transAxes); ax.set(xlabel='Bias magnitude (µm)',xticks=[5,10,25,50]); ax.grid(alpha=.15)
    axes[0].set_ylabel('Coordinate MAE (µm)'); axes[2].legend(ncol=2,fontsize=6,loc='upper right')
    save(fig,'bias_direction_sensitivity',bias,'A single measurement-coordinate offset is added to all three minima. Eight directions, no FEM perturbation and no retraining. Directions measured counterclockwise from +x.')
    fig,ax=plt.subplots(figsize=(3.55,2.7)); g=bias[bias.model=='mlp']
    mm=g.pivot(index='angle_deg',columns='bias_um',values='coordinate_mae_um_degradation_percent_mean')
    im=ax.pcolormesh(np.arange(5)-.5,np.arange(9)-.5,mm.to_numpy(),shading='flat',cmap='viridis',rasterized=False)
    ax.set(xticks=range(4),xticklabels=mm.columns.astype(int),yticks=range(8),yticklabels=mm.index.astype(int),xlabel='Bias magnitude (µm)',ylabel='Bias direction (degrees)')
    cb=fig.colorbar(im,ax=ax,label='MLP MAE degradation (%)')
    cb.solids.set_rasterized(False)
    save(fig,'mlp_bias_degradation',g,'MLP relative coordinate MAE degradation under systematic measurement offsets.')
    combo=d[(d.kind=='combined')&(d.model.isin(NAMES[:3]))]
    fig,ax=plt.subplots(figsize=(4.5,2.8)); x=np.arange(3)
    for j,((sigma,mag,deg),g) in enumerate(combo.groupby(['sigma_um','bias_um','angle_deg'])):
        g=g.set_index('model').loc[NAMES[:3]]; ax.errorbar(x+(j-.5)*.12,g.coordinate_mae_um_mean,yerr=g.coordinate_mae_um_sd,fmt=['o','s'][j],label=f'σ={sigma:g}, b={mag:g} µm, θ={deg:g}°')
    ax.set(xticks=x,xticklabels=[LABELS[n] for n in NAMES[:3]],ylabel='Coordinate MAE (µm)'); ax.legend(fontsize=6); ax.grid(axis='y',alpha=.15)
    save(fig,'combined_noise_bias',combo,'Selected combined perturbations; mean and sample standard deviation across 20 realizations per case. Bias is common to three minima; Gaussian components are independent.')

def applicability_plots():
    d=pd.read_csv(BASE/'results/applicability_domain/separation_metrics.csv'); g=d[d.model=='mlp']; labs=g.interval_mm.tolist()
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.8),sharex=True)
    for ax,c,label in zip(axes,MAIN_METRICS[:2],['Coordinate MAE (µm)','Coordinate RMSE (µm)']):
        for n in NAMES[:3]:
            h=d[d.model==n]; est=h[c].to_numpy(); low=h[c+'_ci_low'].to_numpy(); high=h[c+'_ci_high'].to_numpy()
            ax.errorbar(np.arange(7),est,yerr=np.stack([est-low,high-est]),fmt=MARKERS[n]+'-',color=COLORS[n],label=LABELS[n])
            # Small-sample points without CI remain explicitly visible.
        ax.set(xticks=np.arange(7),xticklabels=labs,xlabel='Minimum separation interval (mm)',ylabel=label); ax.tick_params(axis='x',rotation=45); ax.grid(axis='y',alpha=.15)
    axes[0].legend(fontsize=6)
    save(fig,'separation_errors',d,'Requested unmerged separation bins; 95% configuration bootstrap CIs when n≥30. Empty bins have no estimate; small nonempty bins are descriptive. No extrapolation below accepted coverage.')
    fig,ax=plt.subplots(figsize=(3.55,2.7)); ax.bar(range(7),g.n_configurations,color='#777777')
    for i,num in enumerate(g.n_configurations): ax.text(i,num+max(g.n_configurations)*.018,str(num),ha='center',fontsize=7)
    ax.set(xticks=range(7),xticklabels=labs,xlabel='Minimum separation interval (mm)',ylabel='Evaluation configurations'); ax.tick_params(axis='x',rotation=45); ax.set_ylim(0,max(g.n_configurations)*1.16)
    save(fig,'separation_counts',g[['interval_mm','n_configurations','fraction']],'Counts for the fixed 10,395-configuration evaluation partition. Empty near-threshold bins remain visible.')
    configs=pd.read_csv(BASE/'results/applicability_domain/configuration_errors.csv'); edges=[.15,.25,.5,1,2,4,6,np.inf]
    groups=[configs.loc[(configs.minimum_separation_mm>=lo)&(configs.minimum_separation_mm<hi),'mlp_configuration_mae_um'].to_numpy() for lo,hi in zip(edges[:-1],edges[1:])]
    fig,ax=plt.subplots(figsize=(5.1,2.7)); nonempty=[i for i,a in enumerate(groups) if len(a)]
    ax.boxplot([groups[i] for i in nonempty],positions=nonempty,whis=(5,95),showfliers=False,widths=.55)
    ax.set(xticks=range(7),xticklabels=labs,xlabel='Minimum separation interval (mm)',ylabel='Configuration coordinate MAE (µm)'); ax.tick_params(axis='x',rotation=45)
    save(fig,'separation_error_distributions',configs,'MLP distribution of per-configuration coordinate MAE. Boxes: median and quartiles; whiskers: 5th and 95th percentiles. Individual coordinates are not treated as independent configurations.')

def training_plots():
    d=pd.read_csv(BASE/'results/learning_curves/summary.csv'); fig,axes=plt.subplots(1,2,figsize=(7.2,2.7))
    for ax,c,label in zip(axes,MAIN_METRICS[:2],['Coordinate MAE (µm)','Coordinate RMSE (µm)']):
        ax.errorbar(d.training_size,d[c+'_mean'],yerr=d[c+'_sd'],fmt='o-',color=COLORS['mlp'],label='Main dataset, 3 fits')
        ax.set(xlabel='Training configurations',ylabel=label); ax.grid(alpha=.15)
    save(fig,'learning_curves',d,'Nested subsets of the 41,579-row training pool; common fixed evaluation set. Three independent subset/initialization seeds. Bars: sample SD across fits. Nominal subset size includes the 15% internal early-stopping holdout.')
    original=pd.read_csv(ROOT/'validation_results/learning_curve_merged_29995/learning_curve_metrics.csv')
    csv_out(BASE/'results/learning_curves/original_29995_metrics_preserved.csv',original)
    # Use explicit original headers, preserving data and distinguishing populations.
    fig,ax=plt.subplots(figsize=(3.55,2.7))
    ax.errorbar(d.training_size,d.coordinate_mae_um_mean,yerr=d.coordinate_mae_um_sd,fmt='o-',label='51,974 dataset: 3 fits')
    ax.plot(original.train_rows,original.overall_mae_um,'s--',label='29,995 dataset: original')
    ax.set(xlabel='Training configurations',ylabel='Coordinate MAE (µm)'); ax.legend(fontsize=6); ax.grid(alpha=.15)
    dat=pd.concat([d.assign(dataset='51974'),original.assign(dataset='29995')],ignore_index=True)
    save(fig,'learning_curve_original_comparison',dat,'Separate dataset/split populations, shown for historical comparison only; this is not a paired performance comparison.')
    opt=pd.read_csv(BASE/'results/hyperparameter_search/evaluation_metrics.csv'); orig=pd.read_csv(BASE/'results/reproduction/metrics.csv')
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.7))
    for ax,c,label in zip(axes,MAIN_METRICS[:2],['Coordinate MAE (µm)','Coordinate RMSE (µm)']):
        xx=np.arange(3); ax.bar(xx-.18,orig.set_index('model').loc[NAMES[:3],c],.36,color='#999999',label='Original')
        ax.bar(xx+.18,opt.set_index('model').loc[NAMES[:3],c],.36,color='#0072B2',label='Training-only selection')
        ax.set(xticks=xx,xticklabels=[LABELS[n] for n in NAMES[:3]],ylabel=label); ax.legend(fontsize=6); ax.grid(axis='y',alpha=.15)
    save(fig,'original_optimized_comparison',pd.concat([orig.assign(variant='original'),opt.assign(variant='optimized')]),'Original and optimized models evaluated on the same partition. Hyperparameters chosen using common training-only validation MAE. Original MLP loaded; optimized MLP refitted.')

def angular_plot():
    d=pd.read_csv(BASE/'results/angular_ordering/proximity_metrics.csv'); fig,ax=plt.subplots(figsize=(4.5,2.7))
    for n in NAMES[:3]:
        g=d[d.model==n]; ax.plot(np.arange(len(g)),g.coordinate_mae_um,MARKERS[n]+'-',color=COLORS[n],label=LABELS[n])
    g=d[d.model=='mlp']; labels=[f'{a:g}–{b:g}' for a,b in zip(g.lower_deg,g.upper_deg)]
    ax.set(xlabel='Angular proximity interval to +x (degrees)',ylabel='Coordinate MAE (µm)',xticks=np.arange(len(g)),xticklabels=labels)
    ax.tick_params(axis='x',rotation=35); ax.legend(); ax.grid(alpha=.15)
    save(fig,'angular_ordering_proximity',d,'Descriptive angular-proximity strata with counts in associated CSV. Association is not proof of a causal sorting error.')

if __name__=='__main__':
    bootstrap_plot(); component_plots(); noise_plots(); bias_plots(); applicability_plots(); training_plots(); angular_plot()
    json_out(FIG/'figure_manifest.json',MANIFEST)
    csv_out(BASE/'tables/figure_captions.csv',MANIFEST)
    log(f'plotted {len(MANIFEST)} PDF/PNG/CSV figure sets')
