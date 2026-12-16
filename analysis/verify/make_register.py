# -*- coding: utf-8 -*-
"""Merge the per-stage fact files into outputs/verified_facts.json (single entry point for manuscript numbers)."""
import json, glob, os
MS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
facts, logs = {}, []
for f in sorted(glob.glob(os.path.join(MS, 'outputs', 'facts', '*.json'))):
    R = json.load(open(f, encoding='utf-8'))
    dup = set(R['facts']) & set(facts)
    assert not dup, (f, sorted(dup)[:5])
    facts.update(R['facts']); logs += [f'## {os.path.basename(f)}'] + R['log']
json.dump({'facts': facts, 'log': logs}, open(os.path.join(MS, 'outputs', 'verified_facts.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('verified_facts.json', len(facts), 'facts from', len(glob.glob(os.path.join(MS, 'outputs', 'facts', '*.json'))), 'stages')
