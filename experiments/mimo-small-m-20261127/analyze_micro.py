import gzip
import json
from pathlib import Path
import statistics as st

ROOT=Path(__file__).resolve().parent
report={'scope':'Native single-layer MiMo W4A8, EP8, Graph on; correctness against original installed DeepGEMM.', 'groups':{}}
for group in ('main','node1'):
    base=ROOT/'micro' if group=='main' else ROOT/'micro'/group
    variants={}
    if not base.exists():continue
    for trial in sorted(p for p in base.iterdir() if p.is_dir() and p.name!='node1'):
        variants[trial.name]={}
        for routing in ('model','random'):
            for tokens in (16,32,64,128):
                folder=trial/routing
                ds=[json.loads(p.read_text()) for p in sorted(folder.glob(f't{tokens}-rank*.json'))]
                failures=[json.loads(p.read_text()) for p in folder.glob(f'failed-t{tokens}-rank*.json')]
                if len(ds)!=8:
                    if failures:variants[trial.name][f'{routing}-{tokens}']={'status':'rejected','failures':failures}
                    continue
                assert all(d['graph'] and d['graph_bit_identical_to_eager'] and d['bit_identical_to_base'] for d in ds)
                kernels=[]
                for path in sorted(folder.glob(f't{tokens}-rank*.trace.json.gz')):
                    with gzip.open(path,'rt') as f:events=json.load(f)['traceEvents']
                    kernels.extend(sorted([e for e in events if e.get('cat')=='kernel' and 'mega_moe_l1' in e['name']],key=lambda e:e['ts'])[-15:])
                assert len(kernels)==8*15
                variants[trial.name][f'{routing}-{tokens}']={
                    'status':'pass','tokens_per_rank':tokens,'graph_forwards':16,
                    'pipeline_max_rank_median_us':st.median(max(c) for c in zip(*[d['pipeline_us_per_forward'] for d in ds])),
                    'l1_mean_us':st.mean(e['dur'] for e in kernels),
                    'resources':kernels[0]['args'],'kernel_name':kernels[0]['name'],
                    'global_hashes':ds[0]['global_hashes'],
                    'reference_error_max':max(d['reference_normalized_squared_error'] for d in ds)}
    control=variants.get('base',{})
    for trial,points in variants.items():
        for key,row in points.items():
            reference=control.get(key)
            if row['status']=='pass' and reference:
                assert row['global_hashes']==reference['global_hashes'],(group,trial,key)
                row['pipeline_reduction_percent']=100*(1-row['pipeline_max_rank_median_us']/reference['pipeline_max_rank_median_us'])
                row['l1_reduction_percent']=100*(1-row['l1_mean_us']/reference['l1_mean_us'])
    report['groups'][group]=variants
(ROOT/'micro-summary.json').write_text(json.dumps(report,indent=2)+'\n')
for group,variants in report['groups'].items():
    for trial,points in variants.items():
        for key,r in points.items():
            if r['status']=='pass':
                a=r['resources'];print(group,trial,key,round(r['pipeline_max_rank_median_us'],2),round(r['l1_mean_us'],2),
                    'gain',round(r.get('pipeline_reduction_percent',0),2),'regs',a['registers per thread'],'grid',a['grid'],'block',a['block'])
            else:print(group,trial,key,r['status'])
