"""Build compact chart data from archived experiment events."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
runs=root/'analysis/runs/uncached-restart-20261128'
data={'load':[],'pressure':[],'collision':[]}
for name,label in [('load-four-4096-repeat','Four sessions · smaller batches'),('load-four-8192-heldout','Four sessions · original batches'),('eight-session-heldout','Eight sessions · smaller batches'),('simulator-v2-heldout','Four sessions · final repeat')]:
 events=[json.loads(l) for l in (runs/name/'events.jsonl').read_text().splitlines()]
 ds={e['request_id']:e for e in events if e['event']=='dispatch'};visible={}
 for e in events:
  if e['event']=='visible':visible.setdefault(e['request_id'],e)
 rows=[]
 for e in events:
  if e['event']!='response':continue
  d=ds[e['request_id']];q=d['request'];r=e['response']
  if q['turn_id']==0 or q['new_input_tokens']>2048 or q['input_tokens']>32768:continue
  rows.append({'seconds':visible[e['request_id']]['elapsed_s']-d['elapsed_s']+d['ready_to_dispatch_s'],'turn':q['turn_id']+1,'session':e['session'][-3:]})
 data['load'].append({'label':label,'rows':rows})
for name,label in [('pressure-n8','Eight histories'),('pressure-boundary32','32 histories')]:
 d=json.loads((runs/name/'summary.json').read_text())
 data['pressure'].append({'label':label,'before':d['baseline']['visible_s'],'after':d['pressure']['visible_s']})
for name,label in [('arm-4096','Smaller batches'),('arm-8192','Original batches')]:
 r=json.loads((runs/'paired-collision'/name/'summary.json').read_text())['result']['results']
 data['collision'].append({'label':label,'visible':r[-1]['visible_s'],'action':r[-1]['action_complete_s'],'gap':max(g for x in r[:3] for g in x['chunk_gaps_s'])})
(root/'blog/posts/assets/shared_coding_agent/measured_results.json').write_text(json.dumps(data))
