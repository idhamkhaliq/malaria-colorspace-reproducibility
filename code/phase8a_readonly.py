"""Phase 8A: adapted public procedure for authorized private archives.
Derived from the executed corrected script; the public variant was not rerun over all 40 archives.
Requires numpy, pandas and scikit-learn. No data or predictions bundled.
No training, model loading, new inference, file writes, or raw data export.
Alignment reconstructed from archived notebook evaluation order, not explicit
per-prediction filenames. Literal mapping labels, not verified unique persons.
"""
import argparse, ast, csv, hashlib, io, json, urllib.request
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, roc_auc_score, confusion_matrix,
    precision_score, recall_score, f1_score, brier_score_loss)

UNIT_REFERENCE_PATH = None
SEEDS = [42, 123, 7, 2024, 99]
SPLIT_HASHES = [
'b18ed348f559c2f90f5cc71806c5302296bea7af6490f08dbe3532c0ca3241a6',
'9698fae7fa62a191846dfe6196af6a745c8dc6af5001d9dbca6e5a30efeaec41',
'0719562d2623fd3602cd7f80ca174bd2bb4962eaf314caabcbb6ceb2cdd3352f',
'1fbe3b529d8359e240d4fb2294cc7dccb8152c529469fdcf8823350a49321f86',
'9dee1e6abb0e17b20b8c0e12861584a3b9ca9ba080aa5c44ec229d7fab028673']
SIZES = [(17576,4402,5580),(21097,3240,3221),(20536,3648,3374),(19400,4900,3258),(19214,3616,4728)]
BASE = 'https://data.lhncbc.nlm.nih.gov/public/Malaria/'
MAP_SPEC = [(1,'parasitized',761124,151,'d0367e513397404e980baee2a641bce9ce329a22e62ea9007962dfca2f8418d3'),
            (0,'uninfected',667059,201,'a8577b21e7154724f4bbd18326218e2c63a99b22ab372b79a7530d36df6dab78')]
RESULT_SPECS = {'unit_0_1': ('results/all_results.csv','0d99e0ae039efaba05a775333d4e7ea937e346097fd520fdde072a6c24acc358'),
'canonical': ('canonical_preprocessing/results/canonical_results.csv','74e28e08f5c4722c4432d112b21cf7392e5836e9bb44a42b85bbac8c43ea16a5')}
# Ordered by split, grayscale frozen, grayscale fine-tuned, RGB frozen, RGB fine-tuned.
UNIT_HASHES = [
'1416c81b86faba9bd54ab42843e4e988c9a2c951d414129100072ea7dde0ba0b',
'99e2c620a59e0b64631587ec4b5c6160b730f09f9aaf88cd502a1ef78f0e314b',
'a55348b4d9175b1af15f552afc229617ddb60e05028c3d7ff9d12ac496b5cb22',
'4c44b3fd53a488491042adc1f11d64731bf0f9a3a1fafd7650d6ab34792c2db5',
'42f6dcf41a2c708acc8460366fcd7cbb60a4e26daae3f71f01d0f6532dc772c4',
'41093482bf1f514a498beff1c62668786cbfb6b630794d08d92312d397369ae0',
'37ac1156251b6dc7e2700ce9f946afbc8c9d6dcf8cddc19f23feef950fd17138',
'5cacaa0713f0355438785c14715e3aa8b185a6e2de8bcd47b5e5e614aa398f13',
'1d5adba3792566dc6e0519afa946aa966e288e44fd6f5d44b818fb685ad8c263',
'611522a74d3dfaa8d66e5a738629310c72f91e66dba74b3c1672957a8ee51c13',
'e7e55c39d993607febf2ee60ecfea2b2f1c0c3e7e092bf64b31b8d5b7c4a6596',
'f949ea31ad669cf38315001416a1786ddb0a9c942cdf454acbc081f9d3425f66',
'c4b1ffa2cbb393e2323e88f8ba49231e152f61801ffb40cb052305fb3506e989',
'd05192de367101b6f4e39c1bc01cd9f42bc5d84063b2c06666a44f32385dc57c',
'd5a143b44290103060f76191a8fc24f57063cd0e62694cdb24f5bb3298fc6fb8',
'f46776edc098cdfb84bc3f71096a6feace7a2b90eea1beeaa555a50d00a4b161',
'64c7631d10c85bcde614c0dcba20f1f48dc74a1a4fc8708a668cf0d454080128',
'ef66d832d0765a1708672ccd4c4ce3ef0cb07df5b472e2e0a98f47f7873414e8',
'abdd53309e9e67a52de6342fbc6afb1be0bad0e55e21e1da03e622fed4a9c695',
'486ab0928d1c56c7f434f05ee659e9581a8f8a0edde495c72c05bfca85143c3a']
# Exact historical result-table bytes; recovered from the archived copy,
# independently matched to the provenance manifest. Never write these to Drive B.
UNIT_REFERENCE_SHA = '0d99e0ae039efaba05a775333d4e7ea937e346097fd520fdde072a6c24acc358'
RESULT_TABLE_SOURCES = {}
CONFIGS = [('grayscale','fr'),('grayscale','ft'),('rgb','fr'),('rgb','ft')]
# Published historical notebook versions inspected through repository connector:
SOURCE_BLOBS = {'unit_0_1':'93b7bb9ab9cfbbe10721dddf70d7ba18d24bd09a',
                'canonical':'e1a75aadb81e9302d18d388b5074652ae4d72242'}

def require(ok, message):
    if not ok: raise ValueError(message)

def sha(raw): return hashlib.sha256(raw).hexdigest()
def base(x): return str(x).strip().replace('\\','/').rsplit('/',1)[-1]
def checked_bytes(p, expected, label):
    # Only the original unit-range RESULT TABLE can use the verified archive copy.
    # Split manifests, prediction archives and canonical table checks are unchanged.
    if label == 'unit_0_1 frozen results' and expected == UNIT_REFERENCE_SHA:
        try:
            raw = p.read_bytes()
            actual = sha(raw)
            if actual == expected:
                RESULT_TABLE_SOURCES['unit_0_1'] = {'source':'Drive B original', 'sha256':actual}
                print('Unit-range result table: Drive B checksum MATCH', flush=True)
                return raw
            problem = 'Drive B checksum mismatch'
        except OSError:
            actual = None
            problem = 'Drive B result table missing or unreadable'
        require(UNIT_REFERENCE_PATH is not None, 'Supply --unit-reference with the exact historical table')
        ref = UNIT_REFERENCE_PATH.read_bytes()
        require(sha(ref) == expected, 'Historical reference checksum mismatch: STOP')
        RESULT_TABLE_SOURCES['unit_0_1'] = {'source':'caller-supplied exact archived reference', 'sha256':sha(ref), 'drive_issue':problem, 'drive_observed_sha256':actual}
        print('Unit-range result table: '+problem+'; using byte-verified historical reference (in memory only)', flush=True)
        return ref
    require(p.is_file(), 'Missing '+label)
    raw=p.read_bytes()
    require(sha(raw)==expected, 'SHA-256 mismatch: '+label)
    if label == 'canonical frozen results':
        RESULT_TABLE_SOURCES['canonical'] = {'source':'Drive B original', 'sha256':sha(raw)}
    return raw

def parse_map(raw):
    out=defaultdict(set); rows=0
    for row in csv.reader(io.StringIO(raw.decode('utf-8-sig'))):
        if not any(v.strip() for v in row): continue
        ident=row[0].strip(); value=','.join(v.strip() for v in row[1:] if v.strip())
        try: names=ast.literal_eval(value)
        except (SyntaxError,ValueError): raise ValueError('Invalid official mapping list structure') from None
        require(ident and isinstance(names,list),'Invalid official mapping row')
        rows+=1
        for name in names:
            require(isinstance(name,str) and name.lower().endswith('.png'),'Invalid image field')
            out[base(name)].add(ident)
    return out,rows

def load_mapping():
    maps={}; meta={}
    for label,kind,nbytes,nrows,digest in MAP_SPEC:
        with urllib.request.urlopen(BASE+f'patientid_cellmapping_{kind}.csv',timeout=60) as resp:
            raw=resp.read(5000000)
        require(len(raw)==nbytes and sha(raw)==digest,'Official mapping checksum/size mismatch: '+kind)
        mp,rows=parse_map(raw)
        require(rows==nrows and len(mp)==13779 and all(len(v)==1 for v in mp.values()),'Unexpected official mapping structure: '+kind)
        require(len(set().union(*mp.values()))==nrows,'Unexpected unique mapping-label count: '+kind)
        maps[label]={k:next(iter(v)) for k,v in mp.items()}
        meta[kind]={'sha256':digest,'rows':rows,'images':len(mp)}
    return maps,meta

def read_split(root,i):
    name=f'split_{i}_seed{SEEDS[i]}.csv'
    raw=checked_bytes(root/'splits'/name,SPLIT_HASHES[i],name)
    d=pd.read_csv(io.BytesIO(raw))
    require(set(['filepath','label','group','subset'])<=set(d.columns), 'Unexpected split columns')
    require(len(d)==27558 and set(d.subset)=={'train','val','test'},'Unexpected split rows/subsets')
    require(tuple(int((d.subset==s).sum()) for s in ['train','val','test'])==SIZES[i], 'Unexpected split counts')
    require(set(d.label)=={0,1},'Unexpected labels')
    keys=list(zip(d.label.astype(int),d.filepath.map(base)))
    require(len(set(keys))==27558,'Duplicate logical images')
    return d,keys

def coverage(d,keys,maps):
    require(all(k in maps[y] for y,k in keys),'Incomplete mapping coverage')
    # Exact same label namespace across both files, as in the Phase 7B.2 audit.
    ids=np.array([maps[y][k] for y,k in keys],dtype=str)
    tr=set(ids[d.subset.to_numpy()=='train']); va=set(ids[d.subset.to_numpy()=='val'])
    test=(d.subset.to_numpy()=='test'); ti=ids[test]; y=d.label.to_numpy()[test]
    seen=tr|va
    overlap=np.array([a in seen for a in ti],dtype=bool)
    masks={'full':np.ones(len(y),bool),'overlap':overlap,'mapping_disjoint':~overlap}
    counts={}
    for name,mask in masks.items():
        counts[name]={'n_images':int(mask.sum()),'n_uninfected':int(((y==0)&mask).sum()),
                     'n_parasitized':int(((y==1)&mask).sum()),'n_mapping_labels':len(set(ti[mask]))}
    return masks,counts,{'train_val':len(tr&va),'train_test':len(tr&set(ti)), 'val_test':len(va&set(ti)),
                         'overlap_fraction':float(overlap.mean())}

def verify_prediction(raw,expected,row,d):
    require(sha(raw)==expected,'Prediction SHA-256 mismatch')
    with np.load(io.BytesIO(raw),allow_pickle=False) as z:
        require({'y_test','p_test','y_val','p_val'}<=set(z.files),'Unexpected NPZ schema')
        y,p,yv,pv=[np.asarray(z[k]) for k in ['y_test','p_test','y_val','p_val']]
    require(all(a.ndim==1 for a in [y,p,yv,pv]),'Non-vector predictions')
    # Archived notebook order: original manifest filter, no evaluation shuffle.
    # This validates labels, not within-class identity independently of source code.
    require(np.array_equal(y,d.loc[d.subset=='test','label'].to_numpy()),'Test label sequence mismatch')
    require(np.array_equal(yv,d.loc[d.subset=='val','label'].to_numpy()),'Validation label sequence mismatch')
    require(len(y)==len(p) and len(yv)==len(pv),'Probability length mismatch')
    require(np.isfinite(p).all() and np.isfinite(pv).all() and ((0<=p)&(p<=1)).all() and ((0<=pv)&(pv<=1)).all(),'Invalid probabilities')
    p=p.astype(float); yh=(p>=0.5).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,yh,labels=[0,1]).ravel()
    actual={'accuracy':accuracy_score(y,yh),'auc':roc_auc_score(y,p),'precision':precision_score(y,yh,zero_division=0),
            'recall':recall_score(y,yh,zero_division=0),'f1':f1_score(y,yh,zero_division=0),'brier':brier_score_loss(y,p)}
    require(all(abs(actual[k]-float(row[k]))<=1e-6 for k in actual),'Full-test metric mismatch')
    require(all(int(row[k])==int(v) for k,v in zip(['tn','fp','fn','tp','n_test'],[tn,fp,fn,tp,len(y)])),'Full-test count mismatch')
    return y,p

def evaluate(y,p,mask):
    yy,pp=y[mask],p[mask]
    if not len(yy): return {'accuracy':None,'auc':None}
    return {'accuracy':float(accuracy_score(yy,pp>=0.5)),
            'auc':float(roc_auc_score(yy,pp)) if len(np.unique(yy))==2 else None}

def contrasts(quartet,subset,metric):
    # No pooling across split; compare identical mask in each configuration.
    x=[r[subset][metric] for r in quartet]
    if any(v is None for v in x): return None
    gfr,gft,rfr,rft=x
    return {'frozen_rgb_gap_pp':100*(rfr-gfr),'finetuned_rgb_gap_pp':100*(rft-gft),
            'attenuation_pp':100*((rfr-gfr)-(rft-gft))}

def run(root):
    RESULT_TABLE_SOURCES.clear()
    print('PHASE 8A v2 | READ-ONLY | NO RETRAINING | NO MODEL INFERENCE',flush=True)
    require(root.is_dir() and (root/'splits').is_dir(),'Drive B root missing; mount correct account')
    manifests=[]; universe=None
    for i in range(5):
        d,keys=read_split(root,i)
        if universe is None: universe=set(keys)
        require(set(keys)==universe,'Logical image universe differs')
        manifests.append((d,keys))
    print('Five frozen manifests verified',flush=True)
    maps,meta=load_mapping()
    # Full mapping coverage first, even if prediction verification later fails.
    cov=[]; masksets=[]
    expected_pairs=[(27,29,14),(31,30,17),(28,31,14),(30,31,17),(28,29,14)]
    for i,(d,keys) in enumerate(manifests):
        masks,counts,pairs=coverage(d,keys,maps)
        require(tuple(pairs[k] for k in ['train_val','train_test','val_test'])==expected_pairs[i],'Mapping intersections differ from Phase 7B.2')
        cov.append({'seed':SEEDS[i],**counts,**pairs});masksets.append(masks)
    print('Mapping coverage and split checks complete',flush=True)
    results={}; blocked=[]
    for regime,(rel,h) in RESULT_SPECS.items():
        try:
            raw=checked_bytes(root/rel,h,regime+' frozen results')
            t=pd.read_csv(io.BytesIO(raw))
            if regime=='unit_0_1':t=t[t.tag=='exp1']
            require(len(t)==20 and t.run_id.is_unique,'Unexpected main run inventory')
            results[regime]=t.set_index('run_id')
        except (OSError,ValueError,KeyError): blocked.append({'regime':regime,'reason':'Frozen result table missing, changed, or invalid'})
    per_run=[]; per_split=[]; verified=0
    for regime,t in results.items():
        for i,(d,keys) in enumerate(manifests):
            quartet=[]
            for j,(scheme,ft) in enumerate(CONFIGS):
                tag='exp1' if regime=='unit_0_1' else 'exp5_canonical'
                rid=f'{tag}_{scheme}_{ft}_split{i}'
                try:
                    row=t.loc[rid]
                    require(int(row['split'])==i and row['scheme']==scheme and str(row['finetune']).lower()==str(ft=='ft').lower(),'Run metadata mismatch')
                    digest=UNIT_HASHES[i*4+j] if regime=='unit_0_1' else str(row['preds_sha256'])
                    parent=root if regime=='unit_0_1' else root/'canonical_preprocessing'
                    raw=(parent/'artifacts'/rid/'preds.npz').read_bytes()
                    y,p=verify_prediction(raw,digest,row,d)
                    rec={k:evaluate(y,p,m) for k,m in masksets[i].items()}
                    quartet.append(rec); verified+=1
                    per_run.append({'run_id':rid,'regime':regime,'seed':SEEDS[i],'sha256':digest,**rec})
                except (OSError,ValueError,KeyError,TypeError) as e:
                    # Do not print private paths or image records.
                    reason=str(e) if isinstance(e,ValueError) and str(e) in {'Prediction SHA-256 mismatch','Unexpected NPZ schema','Non-vector predictions','Test label sequence mismatch','Validation label sequence mismatch','Probability length mismatch','Invalid probabilities','Full-test metric mismatch','Full-test count mismatch','Run metadata mismatch'} else 'Archive missing or invalid'
                    blocked.append({'run_id':rid,'reason':reason})
            if len(quartet)==4:
                for subset in masksets[i]:
                    for metric in ['accuracy','auc']:
                        c=contrasts(quartet,subset,metric)
                        per_split.append({'regime':regime,'seed':SEEDS[i],'subset':subset,'metric':metric,'contrast':c})
    summary=[]
    for regime in RESULT_SPECS:
        for subset in ['full','overlap','mapping_disjoint']:
            for metric in ['accuracy','auc']:
                r=[x for x in per_split if x['regime']==regime and x['subset']==subset and x['metric']==metric and x['contrast'] is not None]
                a=np.array([x['contrast']['attenuation_pp'] for x in r])
                summary.append({'regime':regime,'subset':subset,'metric':metric,'n_valid_splits':len(a),
                    'mean_pp':float(a.mean()) if len(a) else None,'sd_pp':float(a.std(ddof=1)) if len(a)>1 else None,
                    'min_pp':float(a.min()) if len(a) else None,'max_pp':float(a.max()) if len(a) else None,
                    'positive_splits':int((a>0).sum()),'seeds':[x['seed'] for x in r]})
    report={'status':'COMPLETE_ARCHIVE_CHECKS' if verified==40 else 'PARTIAL_OR_BLOCKED_ARCHIVE_CHECKS',
        'verified_runs':verified,'expected_runs':40,'source_notebook_git_blobs':SOURCE_BLOBS,
        'alignment':'Reconstructed from inspected notebook evaluation order + exact array labels and historical file hashes and metrics; NPZ has no explicit filenames.',
        'mapping_scope':'Literal mapping labels only; no person-level alias reconciliation.',
        'threshold':0.5,'analysis':'post hoc descriptive; no inferential p-values or population confidence intervals',
        'result_table_sources':dict(RESULT_TABLE_SOURCES), 'blocked':blocked,'coverage':cov,'contrasts_per_split':per_split,'summary':summary,'run_metrics':per_run}
    # Restrict shared output to aggregate metrics and coverage totals, excluding class counts,
    # mapping identifiers, per-run overlap metrics, raw paths and prediction archive hashes.
    safe = project_public(report)
    print(json.dumps(safe, allow_nan=False), flush=True)
    return safe

def project_public(report):
    safe_rows=[]
    for r in report['run_metrics']:
        for subset in ('full','mapping_disjoint'):
            safe_rows.append({'regime':r['regime'],'run_id':r['run_id'],'seed':r['seed'],'subset':subset,**r[subset]})
    return {'status':report['status'],'verified_runs':report['verified_runs'],'expected_runs':report['expected_runs'],
            'alignment':report['alignment'],'mapping_scope':report['mapping_scope'],'threshold':report['threshold'],'analysis':report['analysis'],
            'coverage':[{'seed':r['seed'],'full_test_images':r['full']['n_images'],'overlap_images':r['overlap']['n_images'],'mapping_disjoint_images':r['mapping_disjoint']['n_images']} for r in report['coverage']],
            'summary':[{k:r[k] for k in ('regime','subset','metric','n_valid_splits','mean_pp','sd_pp','positive_splits')} for r in report['summary']],
            'run_metrics':safe_rows}

if __name__=='__main__':
    p=argparse.ArgumentParser(description='Read-only Phase 8A adapted for authorized archives; no raw outputs')
    p.add_argument('--root',required=True,type=Path,help='Authorized frozen experiment directory')
    p.add_argument('--unit-reference',type=Path,help='Optional byte-identical archived original result table')
    args=p.parse_args(); UNIT_REFERENCE_PATH=args.unit_reference
    try:
        res=run(args.root)
        raise SystemExit(0 if res['verified_runs']==40 else 1)
    except (OSError,ValueError,KeyError,TypeError):
        print('PHASE8A_BLOCKED: verify authorized archive, checksums and official mapping access. No private path output.')
        raise SystemExit(1)
