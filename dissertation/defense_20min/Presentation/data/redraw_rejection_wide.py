"""Restyle existing dissertation curves, without generating experimental data.

The 20 vertices are read from the supplied vector PDF, then transformed using
the positions of its axis grid lines. The result is the same polyline, with
only typography, color, line pattern and labels changed. No smoothing or
additional points are introduced. PDF numerical precision limits recovered
coordinates to approximately 1e-7 in F1.
"""
from pathlib import Path
import csv
import hashlib
import json
import numpy as np
import fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent.parent
ASSETS = PROJECT / 'Presentation/assets'
SOURCE = PROJECT / 'images/evirisk_v14_1/IJBC_rejection.pdf'
page = fitz.open(SOURCE)[0]
drawings = page.get_drawings()

# Grid positions are exact plotted reference coordinates read from the PDF.
vertical = sorted(d['rect'].x0 for d in drawings
                  if d['type'] == 's' and len(d['items']) == 1
                  and abs(d['rect'].width) < 1e-5
                  and d['rect'].height > 150
                  and d['color'] is not None
                  and 0.6 < sum(d['color'])/3 < 0.8)
horizontal = sorted((d['rect'].y0 for d in drawings
                     if d['type'] == 's' and len(d['items']) == 1
                     and abs(d['rect'].height) < 1e-5
                     and d['rect'].width > 300
                     and d['color'] is not None
                     and 0.6 < sum(d['color'])/3 < 0.8), reverse=True)
assert len(vertical) == 6 and len(horizontal) == 5
xgrid = np.arange(6)/10
ygrid = np.arange(5)*0.05 + 0.8
xt = np.polyfit(vertical, xgrid, 1)
yt = np.polyfit(horizontal, ygrid, 1)

curve_paths = [d for d in drawings
               if d['type'] == 's' and len(d['items']) == 19
               and all(item[0] == 'l' for item in d['items'])
               and d['rect'].width > 290]
names = ['EviRisk', 'HolUE', 'GalUE', 'MPRisk-4']
assert len(curve_paths) == len(names)
curves = {}
for name, path in zip(names, curve_paths):
    pts = [path['items'][0][1]] + [item[2] for item in path['items']]
    x = np.polyval(xt, [p.x for p in pts])
    y = np.polyval(yt, [p.y for p in pts])
    assert np.max(np.abs(x-np.linspace(0,0.5,20))) < 1e-7
    curves[name] = np.c_[x,y]

with (ROOT/'ijbc_rejection_digitized.csv').open('w', newline='') as f:
    writer = csv.writer(f)
    writer.writerow(['filter_fraction', *names])
    for i in range(20):
        writer.writerow([f'{curves[names[0]][i,0]:.9f}',
                         *[f'{curves[n][i,1]:.9f}' for n in names]])

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'font.size': 17,
    'font.style': 'normal',
    'font.weight': 'normal',
    'axes.labelsize': 17,
    'axes.labelweight': 'normal',
    'axes.titleweight': 'normal',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.edgecolor': '#CCD4DA',
    'axes.labelcolor': '#202C35',
    'text.color': '#202C35',
    'xtick.color': '#59646D',
    'ytick.color': '#59646D',
})
fig, ax = plt.subplots(figsize=(10.5,5.1))
fig.subplots_adjust(left=.11, right=.985, bottom=.27, top=.965)
colors = ['#4C72B0','#DD8452','#55A868','#C44E52']
styles = ['-','--',':','-.']
for name, color, style in zip(names,colors,styles):
    x,y=curves[name].T
    ax.plot(x*100,y,color=color,linestyle=style,
            linewidth=3.1 if name=='EviRisk' else 2.5,label=name,
            solid_capstyle='round')
ax.set_xlim(-1,51)
ax.set_ylim(.78,1.006)
ax.set_xticks([0,10,20,30,40,50])
ax.set_yticks([.8,.85,.9,.95,1.0])
ax.yaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:.2f}'.replace('.',',')))
ax.set_xlabel('Исключено решений, %',labelpad=10)
ax.set_ylabel('F₁ сохранённых решений',labelpad=10)
ax.grid(axis='y',color='#E2E7EA',linewidth=.75)
ax.grid(axis='x',color='#EEF1F3',linewidth=.55)
ax.set_axisbelow(True)
ax.spines[['top','right']].set_visible(False)
ax.tick_params(axis='both',length=3.5,width=.7)
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.23),frameon=False,ncol=4,
          handlelength=2.5,columnspacing=1.25,fontsize=16)
fig.savefig(ASSETS/'ijbc_rejection_wide.pdf',facecolor='white')
fig.savefig(ASSETS/'ijbc_rejection_wide.png',dpi=180,facecolor='white')

areas={n:float(np.trapezoid(curves[n][:,1],curves[n][:,0])) for n in names}
provenance={
    'source': 'images/evirisk_v14_1/IJBC_rejection.pdf',
    'source_sha256': hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
    'source_context': 'Dissertation/evirisk_experiments.tex, fig:evirisk/ijbc_curve',
    'dataset': 'IJB-C', 'FPIR': 0.1,
    'x': 'Fraction of excluded decisions; shown as a percentage in the restyled plot',
    'y': 'F1 on the retained decisions',
    'methods': names,
    'points_per_curve':20,
    'transformation':'Exact PDF polyline vertices mapped with its axis grid coordinates; no smoothing or new points',
    'coordinate_caveat':'Recovered coordinates inherit PDF float precision and are not the original raw experiment CSV',
    'max_axis_fit_error':float(max(np.max(np.abs(np.polyval(xt,vertical)-xgrid)),np.max(np.abs(np.polyval(yt,horizontal)-ygrid)))),
    'areas_recovered_from_pdf':areas,
    'reported_prr_from_generated_evirisk_full_main_tex':dict(zip(names,[.835,.808,.728,.341])),
    'raw_curve_csv_available':False,
    'scope':'Descriptive plot of supplied results only; no experiments were rerun. Do not use recovered values to recompute reported PRR.',
}
(ROOT/'ijbc_rejection_provenance.json').write_text(json.dumps(provenance,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(provenance,ensure_ascii=False,indent=2))
