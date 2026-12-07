"""Structural adaptation of the original Derm7pt plotting entry and shared renderer.
Four separate quantitative panels; exact original PNG/PDF sizes and palette.
Run-level statistics are exploratory: legacy and corrected batches differ.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]; OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'evaluation_X2A'))
import plot_ablation_x2a_breast_bars as br
import plot_derm7pt_bce_test_bars as original
sys.path.insert(0,'/export/home/wuyueting/.codex/skills/nature-figure/scripts')
from audit_panel_alignment import require_matplotlib_panel_alignment
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans'],'font.size':10,'pdf.fonttype':42,'svg.fonttype':'none'})
source=ROOT/'revision_exports/Figure7bc_six_runs_20261110/plotted_runs.csv'
data=pd.read_csv(source)
cot_source=ROOT/'revision_experiment/Derm7pt_CoT_T12_6Runs_20261110/results/six_actual_runs.csv'
cot=pd.read_csv(cot_source).query("label_version == 'official_corrected'").sort_values('run')
assert len(cot)==6 and cot.run.tolist()==list(range(1,7))
metric_names=['Feature agreement','Tendency agreement','MCC','F1']
replacement=cot[['Method','run']+metric_names].copy()
replacement['batch']='CoT_T1.2_official_corrected'
data=pd.concat([data[data.Method!='CoT'],replacement],ignore_index=True)
name_map={'CRysTal':'CR','Linear-Explanation':'LE','CLIP-dissect*':'BiomedCLIP-dissect','CLIP-dissect':'CLIP-dissect','CoT':'CoT'}
data['short']=data.Method.map(name_map)
metric_map={'feature_acc':'Feature agreement','tendency_acc':'Tendency agreement','mcc':'MCC','f1':'F1'}
assert data.groupby('short').size().to_dict()=={'CR':6,'LE':6,'CoT':6,'CLIP-dissect':1,'BiomedCLIP-dissect':1}
assert np.isfinite(data[list(metric_map.values())].to_numpy()).all()
data.to_csv(OUT/'plotted_runs.csv',index=False)
methods={}; counts={};summaries=[]
for method in br.METHOD_ORDER:
    subset=data[data.short==method];counts[method]=len(subset);cell={}
    for key,col in metric_map.items():
        values=subset[col].to_numpy();mean=float(values.mean());sd=float(values.std(ddof=1)) if len(values)>1 else 0.
        cell[key+'_mean']=mean;cell[key+'_var']=sd**2
        summaries.append({'method':method,'metric':col,'mean':mean,'sd':sd if len(values)>1 else np.nan,'n':len(values)})
    methods[method]={'rn50':cell}
infer=original.build_infer_data(methods,counts)
dims=json.loads((OUT/'original_dimensions.json').read_text())
# Original exported bottom-spine coordinates (PDF points), measured from source files.
axis_edges={'feature_acc':(18.332813262939453,272.6278076171875),'tendency_acc':(18.332813262939453,283.7427978515625),'mcc':(28.653125762939453,217.7881317138672),'f1':(18.332813262939453,222.22781372070312)}
old_dir=ROOT/'evaluation_X2A/derm7pt_summary_260505/figures/bce_test_rn50'
hashes={str(f.relative_to(ROOT)):hashlib.sha256(f.read_bytes()).hexdigest() for f in old_dir.glob('*sig.*')}
statistics=[];verification={}
for key,col in metric_map.items():
    fig,axs=br.build_metric_row_figure(methods,key,baseline_method='CR',show_significance=False,backbone_order=['rn50'],bar_style={'bar_width':.8})
    ax=axs[0]
    # Preserve original same-color hatch and outline as well as alpha; transparent
    # previews can conceal these details when displayed without compositing.
    for patch,method in zip(ax.patches,br.METHOD_ORDER):
        patch.set_hatch('//');patch.set_linewidth(2.0);patch.set_facecolor(mpl.colors.to_rgba(br.METHOD_COLORS[method],.45 if key in ('mcc','f1') else .7));patch.set_edgecolor(br.METHOD_COLORS[method])
    w,h=dims[key]['pdf_size_pt'];left,right=axis_edges[key]
    fig.set_size_inches(w/72,h/72)
    ax.set_position([left/w,(h-132.7)/h,(right-left)/w,(132.7-7.2)/h])
    ax.set_ylim(4.64,-.64)
    # All actual runs, with deterministic vertical separation (no x perturbation).
    for yi,method in enumerate(br.METHOD_ORDER):
        vals=data.loc[data.short==method,col].to_numpy()
        offsets=np.linspace(-.25,.25,len(vals)) if len(vals)>1 else np.array([0.])
        rgb=np.array(mpl.colors.to_rgb(br.METHOD_COLORS[method])); pale=tuple(.25*rgb+.75*np.ones(3))
        ax.scatter(vals,yi+offsets,s=13,facecolors=pale,edgecolors=br.METHOD_COLORS[method],linewidths=.8,zorder=7,clip_on=False)
    assert sum(len(c.get_offsets()) for c in ax.collections if isinstance(c, mpl.collections.PathCollection))==20
    others=[m for m in br.METHOD_ORDER if m!='CR']
    raw=[br._p_value_two_independent_cells(infer['CR']['rn50'][key],infer[m]['rn50'][key]) for m in others]
    adjusted=br._bh_adjust(raw)
    stars=[s or 'ns' for s in br._stars_from_adj_p(adjusted,alpha_levels=(.001,.01,.05))]
    xmin,xmax=br._row_xlim(methods,key,backbone_order=['rn50']);span=xmax-xmin
    extent=max(max(data[col]),max(methods[m]['rn50'][key+'_mean']+np.sqrt(methods[m]['rn50'][key+'_var']) for m in br.METHOD_ORDER))
    base=max(methods[m]['rn50'][key+'_mean'] for m in br.METHOD_ORDER)+.10*span;gap=.08*span;arm=.25*gap
    # Same vertical brackets and stacked asterisks as originals; non-significant comparisons omitted.
    for other,p,q,label in zip(others,raw,adjusted,stars):
        y=br.METHOD_ORDER.index(other);level=3-y;x=base+level*gap
        if label != 'ns':
            ax.plot([x,x],[y,4],color='k',linewidth=1.5,clip_on=False)
            ax.plot([x-arm,x],[y,y],color='k',linewidth=1.5,clip_on=False)
            ax.plot([x-arm,x],[4,4],color='k',linewidth=1.5,clip_on=False)
            ax.text(x+arm*.25,(y+4)/2, '\n'.join(label) if label!='ns' else 'ns',va='center',ha='left',fontsize=10,color='k')
        statistics.append({'metric':col,'baseline':'CR','other':other,'n_CR':6,'n_other':counts[other],'test':'two-sided Welch t' if counts[other]>1 else 'two-sided one-sample t vs fixed single-run baseline','p_raw':p,'q_BH_within_metric':q,'label':label,'mean_delta_CR_minus_other':methods['CR']['rn50'][key+'_mean']-methods[other]['rn50'][key+'_mean'],'scope':'exploratory, mixed evaluation batches; fixed test cohort'})
    if key=='feature_acc':
        ax.spines['bottom'].set_color('black');ax.tick_params(axis='x',colors='black')
    ax.set_xlim(xmin,max(xmax,base+3*gap+arm*.25+gap*.4))
    br._apply_xticks(ax,key,(xmin,xmax))
    fig.canvas.draw()
    # Avoid tight bounding-box resizing; the output page is the measured original.
    require_matplotlib_panel_alignment(fig,json_out=OUT/f'{key}_alignment.json',strict=True)
    stem=OUT/f'metric_{key}_test_rn50_sig'
    br._rasterize_hatched_patches(fig)
    fig.savefig(stem.with_suffix('.pdf'),dpi=300,transparent=True)
    # Original PNGs rounded physical dimensions differently; use their exact raster size.
    px,py=dims[key]['png_size_px'];fig.set_size_inches(px/300,py/300)
    fig.savefig(stem.with_suffix('.png'),dpi=300,transparent=True)
    assert Image.open(stem.with_suffix('.png')).size==(px,py)
    verification[key]={'png_px':[px,py],'pdf_pt':[w,h],'points':20,'original_axis_edges_pt':[left,right]}
    plt.close(fig)
pd.DataFrame(statistics).to_csv(OUT/'significance_tests.csv',index=False)
pd.DataFrame(summaries).to_csv(OUT/'mean_sd.csv',index=False)
assert all(hashlib.sha256((ROOT/f).read_bytes()).hexdigest()==v for f,v in hashes.items())
(OUT/'verification.json').write_text(json.dumps({'panels':verification,'original_hashes_unchanged':hashes,'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'cot_source_sha256':hashlib.sha256(cot_source.read_bytes()).hexdigest()},indent=2))
(OUT/'README.txt').write_text('Four separate Derm7pt panels; original PNG and PDF formats, physical page sizes and raster dimensions preserved. Original files were not modified (hash verified).\nMethods top to bottom: CoT, CLIP-dissect, CLIP-dissect*, original LE, new CRysTal. Hatched bars: geometric width .80 plus original 2 pt colored border; y limits (-.64,4.64) inverted; original face alpha .70 for feature/tendency and .45 for MCC/F1. Original DejaVu Sans fonts, color palette, axis line weights, error bars and stacked-star bracket formula retained. Point outline = exact method color; opaque point fill = 25% method color + 75% white. The x range follows the original data-dependent significance-bracket expansion formula.\nBars = mean; error bars = sample SD (ddof=1). Dots = actual runs, with vertical offsets only. CRysTal auxiliary tendency-first repeats 0–5; original LE historical seeds 0–5; CoT temperature=1.2 corrected-label runs 1–6. Two CLIP baselines each have n=1, no invented repeats or SD. 20 dots per panel, 80 overall.\nStatistics follow original code: two-sided Welch t for CR vs LE/CoT; one-sample t against each fixed single-run CLIP value. Benjamini–Hochberg correction across four CR comparisons within each metric (not across all metrics). *** q<.001; ** q<.01; * q<.05; non-significant comparisons have no label or bracket (recorded as ns in the statistics table). Single-run tests do not estimate baseline run variability.\nInterpretation limit: historical LE/CLIP use legacy references/readout, whereas new CRysTal/CoT use corrected references. Labels describe exploratory run-level contrasts between these batches; they do not establish a controlled algorithm improvement on a harmonized evaluation. Repeated runs share test cases; these are not independent patient samples. No significance claim from earlier figures was copied.\nFirst-six selection is by run ID, not outcome; excludes repeats 6–9 / CoT 7–10 per user request. No other observations removed.\n',encoding='utf8')
print(pd.DataFrame(statistics)[['metric','other','q_BH_within_metric','label']].to_string(index=False))
print('SAVED four PNG/PDF pairs; original files unchanged.')
