from pathlib import Path
import sys,json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
import fitz
sys.path.insert(0,'/export/home/wuyueting/.codex/skills/nature-figure/scripts')
from audit_panel_alignment import require_matplotlib_panel_alignment
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
metrics=['Feature agreement','Tendency agreement','MCC','F1']
cr=pd.read_csv(ROOT/'revision_audit_20261110/derm_method_choice/all_runs_pooled.csv')
cr=cr[(cr.variant=='CR_aux_tendency_first') & cr['repeat'].isin(range(6))].sort_values('repeat')
cot=pd.read_csv(ROOT/'revision_experiment/Derm7pt_CoT_10Runs_20261110/results/ten_actual_runs.csv')
cot=cot[(cot.label_version=='official_corrected') & cot.run.isin(range(1,7))].sort_values('run')
rows=[]
for name,df,ids,batch in [('CRysTal',cr,cr['repeat'],'new_aux_corrected'),('CoT',cot,cot.run,'new_corrected')]:
    assert len(df)==6
    for (_,r),i in zip(df.iterrows(),ids):
        rows.append(dict(Method=name,run=int(i),batch=batch,**{m:r[m] for m in metrics}))
for seed in range(6):
    d=ROOT/f'ablation_eval_X2A/v2_derm7pt_bce/LE_linear10/rn50/seed{seed}/activation_prod/idx_111013'
    f=pd.read_csv(d/'feature_summary.csv').query('top_k == 1').iloc[0]
    t=pd.read_csv(d/'tendency_summary.csv').query('top_k == 1').iloc[0]
    rows.append(dict(Method='Linear-Explanation',run=seed,batch='historical_LE_legacy_activation_prod',**dict(zip(metrics,[f.micro_feature_acc,t.micro_acc,t.mcc,t.f1]))))
old=pd.read_csv(ROOT/'revision_exports/Derm7pt_Source_Data_20261109_v6/figure_input_and_actual_comparison.csv')
for source,name in [('CLIP-Dissect','CLIP-dissect'),('CLIP-Dissect* (BiomedCLIP)','CLIP-dissect*')]:
    sub=old[old.Method==source].set_index('Metric')
    rows.append(dict(Method=name,run=0,batch='historical_single_run',**{m:sub.loc[m,'Actual historical mean'] for m in metrics}))
data=pd.DataFrame(rows);data.to_csv(OUT/'plotted_runs.csv',index=False)
summary=data.groupby('Method')[metrics].agg(['mean','std','count']);summary.to_csv(OUT/'mean_sd.csv')
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Liberation Sans','DejaVu Sans'],'font.size':5,'axes.linewidth':.55,'xtick.major.width':.5,'xtick.major.size':2,'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','hatch.linewidth':.35})
original=np.array(Image.open(ROOT/'revision_exports/Figure7_original/Figure_7.png').convert('RGB'))
H,W=original.shape[:2]; assert (W,H)==(2006,1559)
# Original manuscript embedded image: preserve its exact physical and pixel dimensions.
width_pt,height_pt=481.4678039550781,374.1680908203125
fig=plt.figure(figsize=(width_pt/72,height_pt/72),dpi=max(W/(width_pt/72),H/(height_pt/72))+1e-6)
base=fig.add_axes([0,0,1,1]);base.imshow(original);base.axis('off')
# Replace only the Derm7pt quantitative row; retain all other manuscript artwork.
from matplotlib.patches import Rectangle
base.add_patch(Rectangle((334,326),W-334,242,facecolor='white',edgecolor='none'))
methods=['CoT','CLIP-dissect','CLIP-dissect*','Linear-Explanation','CRysTal']
colors=['#F5C275','#8AB7E4','#8A95E4','#FCA94F','#54A69A']
axes=[];point_count=0
for k,(metric,left,right) in enumerate(zip(metrics,[467,856,1372,1685],[819,1235,1645,1980])):
    ax=fig.add_axes([left/W,(H-520)/H,(right-left)/W,178/H]);axes.append(ax)
    for y,(method,color) in enumerate(zip(methods,colors)):
        vals=data.loc[data.Method==method,metric].to_numpy(); n=len(vals)
        ax.barh(y,vals.mean(),height=.77,color=matplotlib.colors.to_rgba(color,.42),edgecolor=color,hatch='///',linewidth=.55,zorder=2)
        if n>1: ax.errorbar(vals.mean(),y,xerr=vals.std(ddof=1),fmt='none',ecolor='#555555',capsize=1.2,elinewidth=.55,capthick=.55,zorder=3)
        jitter=np.linspace(-.23,.23,n) if n>1 else [0]
        ax.scatter(vals,y+np.array(jitter),s=3.1,facecolor=color,edgecolor='#333333',linewidth=.23,zorder=4,clip_on=False)
        point_count+=n
    ax.set_ylim(4.65,-.55)
    if metric=='MCC': ax.set_xlim(-.3,.75);ax.set_xticks([-.3,-.05,.2,.45,.7])
    else: ax.set_xlim(0,1.03);ax.set_xticks(np.linspace(0,1,6))
    ax.set_yticks(range(5))
    if k in (0,2):
        ax.set_yticklabels(['CoT','CLIP-dissect','CLIP-dissect*','Linear-\nExplanation','CRysTal'],fontsize=5)
        ax.get_yticklabels()[-1].set_fontweight('bold')
    else: ax.set_yticklabels([])
    ax.tick_params(axis='y',length=0,pad=1.4)
    ax.tick_params(axis='x',pad=1.6,labelsize=5)
    for side in ['top','right','left']: ax.spines[side].set_visible(False)
assert point_count==80
require_matplotlib_panel_alignment(fig,axes=axes,panel_ids=metrics,row_groups=[metrics],exemptions=[{'panels':metrics,'checks':['panel-width','horizontal-gutter'],'reason':'User requires exact original panel widths and gaps; legacy b and c have different widths.'}],json_out=OUT/'alignment.json',strict=True)
fig.savefig(OUT/'Figure7_full_same_size.png',dpi=max(W/(width_pt/72),H/(height_pt/72))+1e-6)
fig.savefig(OUT/'Figure7_full_same_size.pdf')
# Fixed crop preserves manuscript scale, without tight-bbox resizing.
from matplotlib.transforms import Bbox
crop=(328,0,2006,568)
box=Bbox.from_extents(crop[0]/W*width_pt/72,(H-crop[3])/H*height_pt/72,crop[2]/W*width_pt/72,(H-crop[1])/H*height_pt/72)
base.add_patch(Rectangle((328,260),6,308,facecolor='white',edgecolor='none'))
base.add_patch(Rectangle((328,260),18,60,facecolor='white',edgecolor='none'))
fig.savefig(OUT/'Figure7bc_six_runs.pdf',bbox_inches=box,pad_inches=0)
fig.savefig(OUT/'Figure7bc_six_runs.svg',bbox_inches=box,pad_inches=0)
fig.savefig(OUT/'Figure7bc_six_runs.png',bbox_inches=box,pad_inches=0,dpi=max(W/(width_pt/72),H/(height_pt/72))+1e-6)
full=Image.open(OUT/'Figure7_full_same_size.png');assert full.size==(W,H),full.size
with fitz.open(OUT/'Figure7_full_same_size.pdf') as d:
    assert abs(d[0].rect.width-width_pt)<.001 and abs(d[0].rect.height-height_pt)<.001
(OUT/'README.txt').write_text('Fig. 7b–c: Derm7pt row updated only; thyroid and all other artwork are retained as original raster.\nOriginal full figure size: 2006 x 1559 px; 481.467804 x 374.168091 pt. Crop retains this exact scale.\nBars: mean; error bars: sample SD (ddof=1). Each dot is one actual available run. CRysTal: auxiliary tendency-first, repeats 0–5. Original LE: historical seeds 0–5, activation_prod. CoT: corrected-label runs 1–6. CLIP baselines: one available historical run each, no SD. Total: 20 dots per metric, 80 updated dots.\nCAUTION: Historical LE/CLIP and new CRysTal/CoT use different reference/readout batches. This is a descriptive mixed-batch figure, not a controlled significance comparison. Old Derm7pt significance stars have been removed. Retained thyroid annotations were not reanalysed.\nAll data and selection are in plotted_runs.csv; mean_sd.csv records n, mean and sample SD.\n',encoding='utf8')
print(summary.to_string());print('SAVED; 80 run points; full size verified.')
