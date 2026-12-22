"""Check Table 10 from saved Who&When predictions with no training or external dependencies."""
import argparse
import json
from collections import Counter
from pathlib import Path

if __package__:
    from .whowhen_metrics import agent_match, step_match
else:
    from whowhen_metrics import agent_match, step_match


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verify(root):
    check(step_match(0, '0') and step_match(12, '12') and not step_match(4, '24')
          and not step_match('8', '82') and not step_match('', '')
          and not step_match(None, None) and not step_match('1','10'), 'Step matching')
    check(agent_match(' Agent ', 'Agent') and not agent_match('A', 'AA')
          and not agent_match('Agent', 'agent') and not agent_match('','')
          and not agent_match('Orchestrator','Orchestrator (thought)'), 'Name matching')
    directory = root / 'data/version_transfer/external'
    def load(name):
        x = json.loads((directory / name).read_text(encoding='utf-8-sig'))
        check(x['matching'] == 'exact-v1', name)
        return x['datasets']
    heur = load('whowhen_graphmeta_report.json')
    head = load('whowhen_attribution_head_report.json')
    table = {k: [] for k in ['Most frequent label','Symptom score','Role heuristic','Supervised head']}
    for name, n in [('Hand-Crafted', 58), ('Algorithm-Generated', 126)]:
        gold = None
        for label, result in [('Symptom score', heur[name]['graphmeta_symptom']),
                              ('Role heuristic', heur[name]['graphmeta_root_cause']),
                              ('Supervised head', head[name])]:
            rows = result['predictions']
            labels = {r['file']: (r['gold_agent'], r['gold_step']) for r in rows}
            check(len(rows) == len(labels) == n == result['total'], name)
            check(gold is None or labels == gold, name + ' labels')
            gold = labels
            for field, match in [('agent', agent_match), ('step', step_match)]:
                count = sum(match(r['gold_'+field], r['pred_'+field]) for r in rows)
                check(count == result[field+'_correct'] and count/n == result[field+'_accuracy'], label)
                table[label].append([count,n])
                freq = Counter(r['gold_'+field] for r in rows)
                majority = result['majority_'+field]
                maximum = max(freq.values())
                check(freq[majority['prediction']] == maximum == majority['correct']
                      and majority['accuracy'] == maximum/n, 'Majority '+name)
                if label == 'Symptom score':
                    table['Most frequent label'].append([maximum,n])
    expected = json.loads((directory/'whowhen_exact.json').read_text(encoding='utf8'))
    check(table == expected, 'Table 10')
    return table


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    for name, row in verify(cli.parse_args().root).items():
        print(name, *(f'{k}/{n}' for k,n in row))
    print('PASS Table 10: 184 interactions and 552 paired predictions under exact-v1.')
