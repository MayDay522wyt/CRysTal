"""Exact support sensitivity curve, explicitly separated from primary analysis."""
import sys,json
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
    p=json.loads((HERE/'protocol.json').read_text());plan=json.loads((HERE/'exact_sparsity_sensitivity_plan.json').read_text())
    source=HERE/'sensitivity_exact_support/per_repeat_metrics.csv';data=pd.read_csv(source)
    if len(data)!=4*8*10*3 or not data.groupby(['architecture','cap','repeat']).nnz_total.nunique().eq(1).all():raise ValueError('Incomplete or unequal support controls')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],'font.size':7,'axes.labelsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.7,'legend.frameon':False})
    fig,axes=plt.subplots(2,2,figsize=(7.2047244,5.5118110),sharex=True,sharey=True)
    fig.subplots_adjust(left=.11,right=.97,bottom=.12,top=.82,wspace=.30,hspace=.42)
    colors={'A':'#777777','B':'#D39445','C':'#316A9B'};styles={'A':('o',':'),'B':('s','--'),'C':('^','-')}
    labels={'A':'Single-stage','B':'Category-wise, equal fusion','C':'Full CRysTal'}
    titles={'resnet50':'ResNet-50 (primary)','efficientnet_b0':'EfficientNet-B0','vgg19_bn':'VGG19-BN','vit_b':'ViT-B'}
    summary=data.groupby(['architecture','method','cap']).agg(x=('nnz_mean','mean'),y=('macro_feature','mean'),x_SD=('nnz_mean','std'),y_SD=('macro_feature','std'),n=('repeat','count')).reset_index()
    if not (summary.n==10).all():raise ValueError('Incomplete resamples')
    upper=max(data.nnz_mean.max(),(summary.x+summary.x_SD).max());xmax=float(np.ceil(upper+.3))
    for i,(ax,arch) in enumerate(zip(axes.flat,p['architectures'])):
        for method in ['A','B','C']:
            subset=data[(data.architecture==arch)&(data.method==method)]
            for _,frame in subset.groupby('repeat'):
                frame=frame.sort_values('cap');ax.plot(frame.nnz_mean,frame.macro_feature,color=colors[method],lw=.5,alpha=.13,linestyle=styles[method][1])
            s=summary[(summary.architecture==arch)&(summary.method==method)].sort_values('cap');marker,line=styles[method]
            ax.errorbar(s.x,s.y,xerr=s.x_SD,yerr=s.y_SD,fmt=marker+line,ms=2.4,lw=1.,elinewidth=.55,capsize=1.2,color=colors[method],label=labels[method])
        ax.set_title(titles[arch],fontsize=8,pad=7);ax.text(-.12,1.08,'abcd'[i],transform=ax.transAxes,fontweight='bold',fontsize=8)
        ax.set_xlim(-.25,xmax);ax.set_ylim(0,1);ax.set_yticks([0,.25,.5,.75,1])
        if i>=2:ax.set_xlabel('Matched nonzero concepts per neuron (mean)')
        if i%2==0:ax.set_ylabel('Macro feature-level agreement')
    h,l=axes[0,0].get_legend_handles_labels();fig.legend(h,l,loc='upper center',bbox_to_anchor=(.52,.99),ncol=3)
    fig.text(.52,.92,'Exact support control: post-primary sensitivity',ha='center',fontsize=8)
    out=HERE/'figures';stem=out/'exact_support_sensitivity';fig.canvas.draw()
    require_matplotlib_panel_alignment(fig,json_out=str(stem)+'.alignment.json',overlay_svg=str(stem)+'.alignment.svg',tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(str(stem)+'.pdf')
    fig.savefig(str(stem)+'.svg')
    fig.savefig(str(stem)+'.png',dpi=600)
    fig.savefig(str(stem)+'.tiff',dpi=600)
    plt.close(fig);summary.to_csv(out/'exact_support_curve_source_data.csv',index=False)
    (out/'exact_support_legend.txt').write_text('Exploratory support-control sensitivity specified after primary results were available. For each neuron and each of the eight displayed caps, retain the same count q=min(cap, original positive supports of A, B, C) in all three methods, choosing each method\'s own largest training coefficients with vocabulary-order ties. Only the unpenalized response intercept is recentered on the same weighted training pool. Primary tuning-selected lambdas are unchanged. All four architectures, eight caps and ten paired fitting resamples are retained. Thin lines show individual fits; points and horizontal/vertical error bars show mean and sample SD. Curves connect increasing caps; repeated points at saturated support remain included. This is post-fit pruning sensitivity, not a newly optimized L1 estimator or a replacement for primary results. Image-as-patient units and original cross-split duplicate limitations remain applicable.\n')
    dump(out/'exact_support_figure_mapping.json',dict(reuse='style-only from project primary curve',source=str(source),x='nnz_mean',y='macro_feature',groups=['architecture','method'],replicate='training image-as-patient resample',spread='sample SD',observations_included=len(data),caps_included=plan['caps'],primary_results_unchanged=True))

if __name__=='__main__':main()
