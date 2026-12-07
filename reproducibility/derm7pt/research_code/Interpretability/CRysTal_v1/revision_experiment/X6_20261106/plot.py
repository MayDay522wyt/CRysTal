"""Plot only complete real X6 results; never create placeholder observations."""
import json,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from prepare import HERE,dump

SKILL=Path('/export/home/wuyueting/.codex/skills/nature-figure')
sys.path.insert(0,str(SKILL/'scripts'))
from audit_panel_alignment import require_matplotlib_panel_alignment

def main():
    source=HERE/'results/performance_complexity_all_trials.csv'
    if not source.exists():raise SystemExit('No real X6 results; refusing to generate an illustrative result curve.')
    protocol=json.loads((HERE/'protocol.json').read_text());data=pd.read_csv(source)
    expected=len(protocol['architectures'])*10*len(protocol['lambda_grid'])*3
    if len(data)!=expected or data.duplicated(['architecture','repeat','method','lambda']).any():raise SystemExit('Incomplete/unpaired result grid')
    if not np.isfinite(data[['nnz_mean','macro_feature']]).all().all():raise SystemExit('Undefined observations must be resolved/documented before rendering')
    plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
        'font.size':7,'axes.labelsize':7,'xtick.labelsize':7,'ytick.labelsize':7,'legend.fontsize':7,
        'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.7,'legend.frameon':False})
    out=HERE/'figures';out.mkdir(exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(7.2047244,5.5118110),sharex=True,sharey=True)
    fig.subplots_adjust(left=.11,right=.97,bottom=.12,top=.85,wspace=.30,hspace=.40)
    colors={'A':'#777777','B':'#D39445','C':'#316A9B'}
    styles={'A':('o',':'),'B':('s','--'),'C':('^','-')}
    labels={'A':'Single-stage','B':'Category-wise, equal fusion','C':'Full CRysTal'}
    titles={'resnet50':'ResNet-50 (primary)','efficientnet_b0':'EfficientNet-B0','vgg19_bn':'VGG19-BN','vit_b':'ViT-B'}
    source_points=[]
    for panel,(ax,arch) in enumerate(zip(axes.flat,protocol['architectures'])):
        for method in ['A','B','C']:
            subset=data[(data.architecture==arch)&(data.method==method)]
            for repeat,frame in subset.groupby('repeat'):
                frame=frame.sort_values('lambda',ascending=False)
                ax.plot(frame.nnz_mean,frame.macro_feature,color=colors[method],alpha=.14,lw=.5,linestyle=styles[method][1])
            summary=subset.groupby('lambda').agg(x=('nnz_mean','mean'),y=('macro_feature','mean'),x_SD=('nnz_mean','std'),y_SD=('macro_feature','std'),n=('repeat','count')).sort_index(ascending=False)
            if not (summary.n==10).all():raise SystemExit('Not all ten paired resamples contribute')
            marker,line=styles[method]
            ax.errorbar(summary.x,summary.y,xerr=summary.x_SD,yerr=summary.y_SD,fmt=marker+line,ms=2.4,lw=1.,elinewidth=.55,capsize=1.2,color=colors[method],label=labels[method])
            for alpha,row in summary.iterrows():source_points.append(dict(architecture=arch,method=method,**{'lambda':alpha},**row.to_dict()))
        ax.set_title(titles[arch],fontsize=8,pad=7)
        ax.text(-.12,1.08,'abcd'[panel],transform=ax.transAxes,fontweight='bold',fontsize=8)
        ax.set_xlim(-.5,30.5);ax.set_ylim(0,1);ax.set_xticks([0,10,20,30]);ax.set_yticks([0,.25,.5,.75,1])
        if panel>=2:ax.set_xlabel('Nonzero concepts per neuron (mean)')
        if panel%2==0:ax.set_ylabel('Macro feature-level agreement')
    handles,legend_labels=axes[0,0].get_legend_handles_labels()
    fig.legend(handles,legend_labels,loc='upper center',bbox_to_anchor=(.52,.985),ncol=3,columnspacing=1.8)
    fig.canvas.draw()
    stem=out/'performance_complexity'
    require_matplotlib_panel_alignment(fig,json_out=str(stem)+'.alignment.json',overlay_svg=str(stem)+'.alignment.svg',tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
    fig.savefig(str(stem)+'.pdf');fig.savefig(str(stem)+'.svg');fig.savefig(str(stem)+'.png',dpi=600);fig.savefig(str(stem)+'.tiff',dpi=600);plt.close(fig)
    pd.DataFrame(source_points).to_csv(out/'curve_source_data_mean_SD.csv',index=False)
    (out/'legend.txt').write_text('Performance versus explanation complexity for the three prespecified mappings. Thin lines show all ten paired training-patient bootstrap fits. Points and horizontal/vertical error bars show mean and sample SD at each prespecified lambda. Test patients remain fixed. Lines follow the prespecified lambda path; they are not interpolated or test-selected frontiers. The x axis is the mean number of nonzero concept coefficients per neuron under the frozen support threshold. Primary agreement averages the six BI-RADS categories equally. C-A and C-B paired effects and 2000 test-patient bootstrap confidence intervals are supplied in results/paired_CminusA_CminusB.csv. Intervals condition on the ten fitted resamples and are not multiplicity-adjusted.\n')
    with open(out/'legend.txt','a') as f:f.write('Patient units follow the explicit author assumption of one image per patient. Real patient identity was not independently verified; known byte-identical images across the original splits were retained and disclosed.\n')
    dump(out/'qa_status.json',dict(source_complete=True,rendered_alignment='see alignment.json',pdf_text_audit='pending',pdf_collision_audit='pending',manual_review='pending'))

if __name__=='__main__':main()
