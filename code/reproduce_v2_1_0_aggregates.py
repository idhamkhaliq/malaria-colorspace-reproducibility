#!/usr/bin/env python3
"""Recompute only aggregate summaries; no data download, training or file writes."""
import csv, math, statistics
from pathlib import Path
from collections import defaultdict
ROOT = Path(__file__).resolve().parents[1]
def read(name):
    with (ROOT / 'results' / name).open(newline='', encoding='utf-8') as f:
        return list(csv.DictReader(f))
def close(a,b,tol=5.1e-7):
    assert math.isclose(float(a),float(b),rel_tol=0,abs_tol=tol),(a,b)

def main():
    h=read('historical_run_metrics.csv'); assert len(h)==50
    group=defaultdict(list)
    for r in h:
        if r['configuration']=='primary': group[tuple(r[k] for k in ('preprocessing','representation','finetune'))].append(r)
    assert len(group)==8 and all(len(q)==5 and {int(r['split_seed']) for r in q}=={42,123,7,2024,99} for q in group.values())
    for s in read('main_factorial_2x2x2_summary.csv'):
        q=group[tuple(s[k] for k in ('preprocessing','representation','finetune'))]
        for m in ('accuracy','precision','recall','f1','auc','brier'): close(statistics.mean(float(r[m]) for r in q),s[m+'_mean'])
        close(statistics.stdev(float(r['accuracy']) for r in q),s['accuracy_sd'])
    rows=read('phase8a_full_disjoint_metrics.csv'); assert len(rows)==80
    groups=defaultdict(dict)
    for r in rows:
        key=(r['preprocessing'],int(r['split_seed']),r['test_subset'])
        cfg=(r['representation'],r['training_regime']); assert cfg not in groups[key]
        groups[key][cfg]=r
    assert len(groups)==20
    vals=defaultdict(list)
    for (prep,seed,subset),q in groups.items():
        assert set(q)=={('rgb','frozen'),('rgb','fine_tuned'),('grayscale','frozen'),('grayscale','fine_tuned')}
        assert len({r['n_images'] for r in q.values()})==1
        for m,col in [('accuracy','accuracy'),('auc','roc_auc')]:
            gfr,gft,rfr,rft=(float(q[(rep,ft)][col]) for rep,ft in [('grayscale','frozen'),('grayscale','fine_tuned'),('rgb','frozen'),('rgb','fine_tuned')])
            vals[prep,subset,m].append(100*((rfr-gfr)-(rft-gft)))
    n=0
    for s in read('phase8a_summary.csv'):
        if s['subset']=='overlap': continue
        v=vals[s['regime'],s['subset'],s['metric']]; assert len(v)==int(s['n_valid_splits'])==5
        close(statistics.mean(v),s['mean_pp'],1e-10); close(statistics.stdev(v),s['sd_pp'],1e-10)
        assert sum(x>0 for x in v)==int(s['positive_splits'])
        print(s['regime'],s['subset'],s['metric'],f"{statistics.mean(v):.4f} pp",f"SD {statistics.stdev(v):.4f}")
        n+=1
    assert n==8
    cov=read('phase8a_coverage.csv'); assert len(cov)==5
    for r in cov:
        n0,n1,n2=(int(r[k]) for k in ('full_test_images','overlap_images','mapping_disjoint_images'))
        assert n0==n1+n2; close(100*n1/n0,r['overlap_percent'],1e-10)
    print('PASS: 50 historical aggregate rows; 8 factorial summaries; 80 sensitivity rows; 8 independently recomputed sensitivity summaries; coverage totals. Overlap-only summary is reported, not independently recomputed.')
if __name__=='__main__':main()
