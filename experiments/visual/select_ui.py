from screens import read,sha,save,D,cases
from pathlib import Path
import json,collections
targets={'6282':'a sortable table with three teams','5243':'three radio buttons with Monthly selected','2695':'a circular progress meter','6227':'two input fields for name and email','7025':'the filter checkboxes and Clear Filters button','6490':'three numbered labels with separators','6296':'a multiline heading for the international shipping dashboard','6307':'a sorted table of teams and attempts','6239':'Activity and Archive tabs with active panel text','6494':'a Brightness slider','6293':'a multicolor circular meter','6722':'a three-row group of names and values','2131':'a dark selector with a dropdown arrow','6246':'a bar chart with positive and negative bars','6600':'a region selector, availability check box and Apply filters button'}
skip={'6749':'missing group API','2061':'Safari dependency','2124':'IE11 dependency','6438':'calendar boundary behavior','6350':'drag and drop behavior'}
def select():
    split={t:k for k,v in read(Path('data/version_transfer/v25/splits.json'))['splits'].items() for t in v['task_ids']}
    ids={json.loads(s)['task_id'] for s in Path('data/traces/autogen/autogen_traces.jsonl').read_text(encoding='utf-8-sig').splitlines()}
    tasks={t['task_id']:t for t in map(json.loads,open('data/output/task_manifest.jsonl',encoding='utf-8-sig')) if t['task_id'] in ids}
    items=[];excluded=[]
    for tid,t in sorted(tasks.items()):
        k=tid.split('-')[-1]
        if t['repo']!='grommet/grommet' or k not in targets:
            excluded.append([tid,skip.get(k,'linting task')]);continue
        row=dict(task_id=tid,id=k,title=t['prompt'].splitlines()[0][:150],target=targets[k],source_commit=t['meta']['base_commit'],
                 split=split[tid],phase='pilot' if k in {'6296','6494'} else 'batch')
        items.append(row)
    assert len(items)==15 and len(excluded)==15 and all(t['split']=='train' for t in items if t['phase']=='pilot')
    plan=dict(cases=items,excluded=excluded,versions=read(D/'package.json'),views=5,scope='issue-inspired Grommet component tests, not historical bug reproductions',seed=42)
    if (D/'plan.json').exists():assert read(D/'plan.json')==plan
    save(D/'plan.json',plan)
    print(collections.Counter(c['split'] for c in items))
if __name__=='__main__':select()
