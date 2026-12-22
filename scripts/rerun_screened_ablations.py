"""Repeat the five SSDE configurations on the two screened splits, with one fixed seed."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ['full','no_visual','no_dtw','no_cross_match','no_raw_shortcut']
SIZES = {'with_benign':[1959,420,383], 'without_benign':[1638,351,320]}


def digest(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()


def read(f):
    return json.loads(f.read_text(encoding='utf-8-sig'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--v25',type=Path, required=True)
    parser.add_argument('--out',type=Path, required=True)
    parser.add_argument('--jobs',type=int,default=1)
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    v = args.v25
    out = args.out
    src = ROOT/'scripts/train_eval.py'
    config = ROOT/'experiments/version_transfer/offline.yaml'
    assert digest(v/'splits.json') == '8713eab5f6f0abba7131d5a47afc6a663586fc2bdeb69cef7e4fc58a54cade57'
    assert digest(v/'graphs/graph_manifest.jsonl') == '3eb949d8428a65320fe1b168f95eb7d7a1e81f717262a519f714872ed274210c'
    out.mkdir(parents=True,exist_ok=True)
    env = dict(os.environ, PYTHONHASHSEED="0", CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1",
               TRANSFORMERS_OFFLINE="1", PYTHONUTF8="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    def run(job):
        scenario,name = job
        base=out/f'{scenario}_{name}'
        def dest(suffix):
            return base.with_suffix('.'+suffix)
        params=[sys.executable,'-B','-u',str(src),'--config',str(config),
                '--graphs-dir',(v/'graphs').as_posix(),'--split-file',(v/'splits.json').as_posix(),
                '--loss','bce','--epochs','8','--ssde-ablation',name,'--output-json',str(dest('json')),
                '--output-model',str(dest('pt')),'--output-predictions-jsonl',str(dest('jsonl'))]
        if scenario=='without_benign':
            params.append('--exclude-synthetic-benign')
        done=dest('done.json')
        if done.exists() and args.resume:
            meta=read(done)
            assert all(digest(dest(ext))==meta[ext] for ext in ['json','jsonl','pt','log'])
            return
        if done.exists() or (dest('log').exists() and not args.resume):
            raise FileExistsError(base)
        print('Starting',base.name,time.strftime('%H:%M:%S'),flush=True)
        start=time.perf_counter()
        with dest('log').open('w',encoding='utf-8') as fp:
            c=subprocess.run(params,env=env,stdout=fp,stderr=subprocess.STDOUT)
        if c.returncode!=0:
            print('Failed',base.name,c.returncode,flush=True)
            raise RuntimeError(base.name)
        report=read(dest('json'))
        assert report['model']['ssde_ablation']==name and report['epochs']==8
        assert [report['split_sizes'][x] for x in ('train','val','test')]==SIZES[scenario]
        assert len(dest('jsonl').read_text(encoding='utf8').splitlines())==sum(SIZES[scenario])
        meta={ext:digest(dest(ext)) for ext in ['json','jsonl','pt','log']}
        meta.update(seconds=round(time.perf_counter()-start,3),trainer=digest(src),config=digest(config))
        done.write_text(json.dumps(meta,indent=2),encoding='utf8')
        print('Finished',base.name,meta['seconds'],flush=True)
    items=[(k,n) for n in NAMES for k in SIZES]
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(run,items))


if __name__=='__main__':
    main()
