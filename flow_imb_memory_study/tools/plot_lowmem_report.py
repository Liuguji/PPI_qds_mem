"""Render standalone report figures from the preserved raw measurements."""
import argparse
import json
from pathlib import Path
from statistics import median

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

STUDY = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--results',type=Path,default=STUDY/'validation_results/rhs_nonzero_20261104/results')
    parser.add_argument('--verification',type=Path,default=STUDY/'validation_results/rhs_nonzero_20261104/version_verification')
    parser.add_argument('--output',type=Path,default=STUDY/'report_assets/rhs_lowmem_20261104')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
        'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none',
        'figure.facecolor':'white','savefig.facecolor':'white'})
    colors={'original':'#375A7F','lowmem':'#008579'}
    cases=[('ode',30,30),('ode',49,8),('pipeline',30,30)]
    values={variant:[] for variant in colors}
    for kind,n,b in cases:
        for variant in colors:
            path=args.results/f'{kind}_n{n}_b{b}_t0.3_{variant}.json'
            rows=json.loads(path.read_text())['rows']
            values[variant].append(median(r['peak_allocated_bytes'] for r in rows)/2**30)
    fig,ax=plt.subplots(figsize=(8.8,4.7),layout='constrained')
    width=.34
    for variant,shift in (('original',-width/2),('lowmem',width/2)):
        bars=ax.bar([i+shift for i in range(3)],values[variant],width,
                    color=colors[variant],label=variant)
        ax.bar_label(bars,fmt='%.3f',padding=4)
    for i in range(3):
        reduction=100*(1-values['lowmem'][i]/values['original'][i])
        ax.text(i,max(values[v][i] for v in colors)+.75,f'{reduction:.1f}% less',
                ha='center',fontweight='bold',color='#164B45')
    ax.set_xticks(range(3),['One ODE call\nn=30, b=30','One ODE call\nn=49, b=8',
                           'Full short pipeline\nn=30, all 30 operators'])
    ax.set_ylabel('Peak allocated memory (GiB)')
    ax.set_ylim(0,14.4)
    ax.set_title('Nonzero physical time; all six state components retained',pad=14)
    ax.grid(axis='y',alpha=.18)
    ax.set_axisbelow(True)
    ax.legend(frameon=False)
    for ext in ('png','svg'):
        fig.savefig(args.output/f'peak_memory.{ext}',dpi=180)
    plt.close(fig)

    initial=json.loads((args.verification/'timing.json').read_text())
    repeat=json.loads((args.verification/'timing_repeat.json').read_text())
    fig,axes=plt.subplots(3,1,figsize=(9,7.6),sharex=True,sharey=True,layout='constrained')
    for ax,first,later in zip(axes,initial['cases'],repeat['cases']):
        ax.axvspan(.5,5.5,color='#E8E9EC',alpha=.55,zorder=0)
        ax.axvline(5.5,color='#8A8A8A',lw=1,ls='--')
        for variant in colors:
            a=[r['wall_s'] for r in first['rows'][variant]]
            b=[r['wall_s'] for r in later['rows'][variant]]
            offset=-.09 if variant=='original' else .09
            for start,data in ((1,a),(6,b)):
                xs=[start+i+offset for i in range(len(data))]
                ax.plot(xs,data,'o-',lw=1.15,ms=4.5,color=colors[variant],alpha=.9)
                bad=[(x,y) for x,y in zip(xs,data) if y>3]
                if bad:
                    ax.scatter([x for x,y in bad],[y for x,y in bad],s=70,
                        facecolors='none',edgecolors='#C1493B',linewidths=1.3,zorder=4)
        ax.set_title(f'Physical t = {first["t"]:g}',loc='left',fontsize=10)
        ax.set_ylabel('Wall time (s)')
        ax.set_ylim(0,7)
        ax.grid(axis='y',alpha=.18)
    axes[-1].set_xticks(range(1,13))
    axes[-1].set_xlabel('Paired trial (1–5 initial; 6–12 repeat; alternating execution order)')
    axes[0].legend(handles=[Line2D([0],[0],color=colors[v],marker='o',label=v) for v in colors],
                   frameon=False,loc='upper right')
    fig.suptitle('All timing samples retained, including slow trials (>3 s circled)',fontsize=12)
    for ext in ('png','svg'):
        fig.savefig(args.output/f'timing_all_trials.{ext}',dpi=180)
    plt.close(fig)
    (args.output/'figure_data.json').write_text(json.dumps(dict(memory_gib=values,
        cases=cases,timing_initial=initial['cases'],timing_repeat=repeat['cases']),indent=2))
    print('Wrote two figures (PNG/SVG) and figure_data.json')


if __name__=='__main__':
    main()
