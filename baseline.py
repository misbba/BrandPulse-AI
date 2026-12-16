from pathlib import Path
import csv,json,math
BASE=Path(__file__).resolve().parent
def load(name):
 with (BASE/'data'/name).open(newline='') as f:return list(csv.DictReader(f))
def save(name,rows):
 with (BASE/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

import re
rows=load('texts.csv');pos={'useful','solved','reliably','love','smooth','easy','excellent','fair','fast','helpful','perfectly'};neg={'crashing','ignored','unavailable','confusing','failed','broken','twice','slow','irrelevant','lost'};pred=[];metrics={}
for r in rows:
 words=set(re.findall(r'[a-z]+',r['text'].lower()));score=len(words&pos)-len(words&neg);p='positive' if score>0 else 'negative' if score<0 else 'neutral';pred.append(dict(text_id=r['text_id'],predicted_label=p))
lookup={r['text_id']:r['predicted_label'] for r in pred}
for split in ['validation','test']:
 group=[r for r in rows if r['split']==split];f1=[]
 for label in ['positive','negative','neutral']:
  tp=sum(r['label']==label and lookup[r['text_id']]==label for r in group);fp=sum(r['label']!=label and lookup[r['text_id']]==label for r in group);fn=sum(r['label']==label and lookup[r['text_id']]!=label for r in group);f1.append(2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else 0)
 metrics[split]={'n':len(group),'macro_f1':sum(f1)/3}
save('predictions.csv',pred);(BASE/'metrics.json').write_text(json.dumps(metrics,indent=2));print('Saved predictions.csv and metrics.json')
