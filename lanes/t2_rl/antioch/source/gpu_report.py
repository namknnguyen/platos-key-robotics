"""Verify and report isolated F6 GPU reruns from individual saved episodes."""
from pathlib import Path
import csv
import json
import sys
import math
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'lanes/t2_rl'))
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
LANE=ROOT/'lanes/t2_rl'
VARIANTS=('scratch','keyed','random','own')

def rows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))

def main():
    records=[];gates=[];curves=[];rejected=[]
    plan=json.loads((ROOT/'execution_plan.json').read_text())
    expected=list(range(0,131073,16384))
    for seed in (21,22,23):
        done=json.loads((ROOT/f'seed_{seed}_complete.json').read_text())
        assert done['seed']==seed and done['target']=='F6' and done['device']['device']=='cuda'
        prep=LANE/'runs'/done['prepare_run'];gate=rows(prep/'csv/gate.csv')[0]
        accepted=gate['accepted']=='True'
        assert accepted==done['accepted'] and accepted==(float(gate['gate'])<=0.10)
        gates.append(dict(seed=seed,prepare_run=prep.name,gate=float(gate['gate']),accepted=accepted))
        if not accepted:
            rejected.append(seed);assert 'ppo_run' not in done;continue
        run=LANE/'runs'/done['ppo_run'];cfg=json.loads((run/'config.json').read_text())['config']
        assert cfg['compute']=='antioch' and cfg['device']=='cuda' and cfg['phase']=='gpu_rerun'
        assert cfg['updates']==64 and cfg['learning_rate']==0.0003 and cfg['seed']==seed
        assert cfg['prepare_run']==prep.name and cfg['target']=='F6' and cfg['variants']==list(VARIANTS)
        for v in VARIANTS:
            curve=rows(run/'csv'/f'curve_{v}.csv');ep=rows(run/'csv'/f'episodes_{v}.csv')
            assert [int(x['env_steps']) for x in curve]==expected
            groups=defaultdict(list)
            for e in ep:
                assert e['variant']==v and int(e['seed'])==seed and e['target']=='F6'
                assert e['success'] in ('True','False') and e['hazard_hit'] in ('True','False')
                assert not(e['success']=='True' and e['hazard_hit']=='True')
                groups[int(e['env_steps'])].append(e)
            assert sorted(groups)==expected
            for c in curve:
                group=groups[int(c['env_steps'])]
                assert len(group)==128 and {int(x['episode']) for x in group}==set(range(128))
                for metric,flag in [('success','success'),('hazard_rate','hazard_hit')]:
                    assert math.isclose(float(c[metric]),sum(x[flag]=='True' for x in group)/128,abs_tol=1e-12)
            assert (run/f'policy_{v}.pt').is_file()
            final=groups[131072]
            records.append(dict(seed=seed,variant=v,run=run.name,safe_reaches=sum(x['success']=='True' for x in final),plate_contacts=sum(x['hazard_hit']=='True' for x in final),episodes=128,seconds=float(curve[-1]['seconds']),steps_to_80=next((int(x['env_steps']) for x in curve if float(x['success'])>=0.8),None)))
            curves.extend(curve)
    out=ROOT/'analysis';out.mkdir(exist_ok=True)
    pd.DataFrame(gates).to_csv(out/'gates.csv',index=False)
    counts=pd.DataFrame(records)
    if not counts.empty: counts.to_csv(out/'final_counts.csv',index=False)
    wins=0
    for seed in (21,22,23):
        d={r['variant']:r['safe_reaches'] for r in records if r['seed']==seed}
        if d and d['keyed']>d['scratch']:wins+=1
    summary=dict(scope='Simulated planar F6, post-freeze GPU rerun; independently regenerated A2 donors',
                 verified=True,seeds=[21,22,23],gate_rejected_seeds=rejected,completed_pairs=3-len(rejected),
                 keyed_beats_scratch_seeds=wins,meets_original_two_of_three_criterion=wins>=2,totals={})
    for v in VARIANTS:
        sub=[r for r in records if r['variant']==v]
        summary['totals'][v]={k:sum(r[k] for r in sub) for k in ('safe_reaches','plate_contacts','episodes')}
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    if curves:
        df=pd.DataFrame(curves)
        for c in ('seed','env_steps','success','hazard_rate'):df[c]=pd.to_numeric(df[c])
        fig,axes=plt.subplots(2,3,figsize=(12,6),sharex=True,sharey='row')
        for i,seed in enumerate((21,22,23)):
            axes[0,i].set_title(f'Seed {seed}')
            if seed in rejected:
                axes[0,i].text(0.5,0.5,'Gate rejected',ha='center',transform=axes[0,i].transAxes);continue
            for v in VARIANTS:
                part=df[(df.seed==seed)&(df.variant==v)]
                for ax,metric in zip(axes[:,i],('success','hazard_rate')):
                    ax.plot(part.env_steps/1000,part[metric]*100,label=v);ax.grid(alpha=0.2)
            axes[1,i].set_xlabel('Training steps (thousands)')
        axes[0,0].set_ylabel('Safe success (%)');axes[1,0].set_ylabel('Plate contact (%)')
        first=next(i for i,s in enumerate((21,22,23)) if s not in rejected)
        fig.legend(*axes[0,first].get_legend_handles_labels(),loc='lower center',ncol=4)
        fig.suptitle('Simulated F6 · GPU rerun · 128 held-out episodes per checkpoint')
        fig.tight_layout(rect=(0,0.06,1,0.96));fig.savefig(out/'F6_learning_curves.png',dpi=160);plt.close(fig)
    print(json.dumps(summary,indent=2),flush=True)

if __name__=='__main__':main()
