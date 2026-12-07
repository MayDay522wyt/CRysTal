"""All observed Derm7pt lambda points and predeclared support controls."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare import HERE,dump
sys.path.insert(0,'/export/home/wuyueting/.codex/skills/nature-figure/scripts')
from audit_panel_alignment import require_matplotlib_panel_alignment

def main():
    a=pd.read_csv(HERE/'results/performance_complexity_all_trials.csv')
    b=pd.read_csv(HERE/'sensitivity_exact_support/per_repeat_metrics.csv')
    assert len(a)==420 and len(b)==240
    assert b.groupby(['cap','repeat']).nnz_total.nunique().eq(1).all()
    assert np.isfinite(a[['nnz_mean','macro_feature']]).all().all()
    assert np.isfinite(b[['nnz_mean','macro_feature']]).all().all()
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':7,
        'axes.labelsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'svg.fonttype':'none','pdf.fonttype':42,
        'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.7,'legend.frameon':False})
    fig,axes=plt.subplots(1,2,figsize=(7.2047244,3.5433071),sharey=True)
    fig.subplots_adjust(left=.10,right=.97,bottom=.21,top=.76,wspace=.30)
    colors={'A':'#777777','B':'#D39445','C':'#316A9B'};styles={'A':('o',':'),'B':('s','--'),'C':('^','-')}
    labels={'A':'A Single-stage','B':'B Equal fusion','C':'C Learned fusion'}
    tables=[]
    for i,(ax,data,key,title) in enumerate(zip(axes,[a,b],['lambda','cap'],['Shared lambda grid','Exact support sensitivity'])):
        for method in ['A','B','C']:
            d=data[data.method==method]
            for _,part in d.groupby('repeat'):
                part=part.sort_values(key,ascending=key=='cap')
                ax.plot(part.nnz_mean,part.macro_feature,color=colors[method],lw=.5,alpha=.14,linestyle=styles[method][1])
            s=d.groupby(key).agg(x=('nnz_mean','mean'),y=('macro_feature','mean'),x_SD=('nnz_mean','std'),y_SD=('macro_feature','std'),n=('repeat','count')).sort_index(ascending=key=='cap')
            assert s.n.eq(10).all()
            marker,line=styles[method];ax.errorbar(s.x,s.y,xerr=s.x_SD,yerr=s.y_SD,fmt=marker+line,ms=2.6,lw=1,elinewidth=.55,capsize=1.2,color=colors[method],label=labels[method])
            frame=s.reset_index();frame['panel']='ab'[i];frame['method']=method;tables.append(frame)
        ax.set_title(title,fontsize=8,pad=8);ax.text(-.15,1.10,'ab'[i],transform=ax.transAxes,fontweight='bold',fontsize=8)
        ax.set_xlim(-.5,23.5);ax.set_xticks([0,5,10,15,20,23]);ax.set_ylim(0,1);ax.set_yticks([0,.25,.5,.75,1])
        if i==1:
            grouped=data.groupby(['method','cap']).nnz_mean.agg(['mean','std'])
            upper=max(float(data.nnz_mean.max()),float((grouped['mean']+grouped['std']).max()))
            xmax=float(np.ceil(upper+.3))
            ax.set_xlim(-.2,xmax);ax.set_xticks(np.arange(0,xmax+1,1))
        ax.set_xlabel('Nonzero concepts per neuron (mean)')
    axes[0].set_ylabel('Macro feature-level agreement')
    h,l=axes[0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.52,.99),ncol=3,columnspacing=1.2)
    fig.text(.52,.86,'Derm7pt | frozen ResNet-50 / BCE',ha='center',fontsize=8)
    out=HERE/'figures';out.mkdir(exist_ok=True);stem=out/'Derm7pt_X6_performance_complexity';fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=str(stem)+'.alignment.json',overlay_svg=str(stem)+'.alignment.svg',tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(str(stem)+'.pdf');fig.savefig(str(stem)+'.svg');fig.savefig(str(stem)+'.png',dpi=600);fig.savefig(str(stem)+'.tiff',dpi=600);plt.close(fig)
    pd.concat(tables,ignore_index=True).to_csv(out/'curve_source_data_mean_SD.csv',index=False)
    (out/'figure_legend.txt').write_text('Derm7pt explanation ablation with the frozen historical ResNet-50/BCE model. Panel a includes all 14 shared lambda values and all ten paired training-image-unit fitting resamples for A, B and C. Panel b includes all eight predeclared training-weight-only exact-support caps; this secondary post-fit pruning control is not a reoptimized L1 estimator. Thin lines show individual fits; points and horizontal/vertical error bars show means and sample SDs across ten fits, not confidence intervals. All seven fixed concept categories and 395 test images are retained. The panels use different x-axis ranges; panel b spans every observed support count and its SD extent. Original legacy split and 23-concept vocabulary are preserved. One image is treated as one patient by author assumption; real patient identity is unverified. Historical test results were already known before this new protocol. All new A/B/C tuning selections were locked before new mapping-derived test scoring.\n')
    dump(out/'figure_mapping.json',dict(reuse='style-only from existing project performance-complexity figure',
        x='mean nonzero training coefficients per neuron',y='equal macro feature agreement across seven categories',
        replicate='paired training-image-unit bootstrap fit',spread='sample SD',primary_observations=420,support_observations=240,
        all_observations_retained=True,transforms='none',selection_on_test_outcome=False))

if __name__=='__main__':main()
