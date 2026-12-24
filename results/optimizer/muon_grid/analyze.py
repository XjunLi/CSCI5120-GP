import json,csv,itertools,statistics as st
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
lr=[.5,.75,1.,1.25,1.5]
wd=[.25,.5,.75]
seeds=[42,43,44]
scores={}
rows=[]
for p in sorted(Path('.').glob('s*-lr*-wd*.json')):
 d=json.loads(p.read_text())
 c=d['config']
 key=c['matrix_lr_scale'],c['warmdown'],d['seed']
 assert key not in scores and d['steps']==730 and d['tokens']==23920640 and d['artifact_bytes']<=16000000 and d['status']=='ok'
 assert c['optimizer']=='muon_adamw' and c['weight_decay']==.2
 scores[key]=d['val_bpb']
 rows.append([*key,*[d[k] for k in 'val_bpb steps tokens artifact_bytes training_seconds gpu model_sha256'.split()]])
assert set(scores)==set(itertools.product(lr,wd,seeds))
def save(name,header,data):
 with open(name,'w') as f:
  w=csv.writer(f)
  w.writerow(header.split())
  w.writerows(data)
save('trials.csv','matrix_lr_scale warmdown seed val_bpb steps tokens artifact_bytes training_seconds gpu model_sha256',rows)
def values(x,y):
 return np.array([scores[x,y,s] for s in seeds])
base=values(1,.5)
grid=[]
for x,y in itertools.product(lr,wd):
 a=values(x,y)
 grid.append([x,y,*a,a.mean(),st.stdev(a),(base-a).mean()])
grid.sort(key=lambda r:r[5])
save('grid.csv','matrix_lr_scale warmdown seed42 seed43 seed44 mean_bpb sample_sd baseline_minus_mean',grid)
for r in grid: print(' '.join(f'{v:.6f}' for v in r))
print('total seconds',sum(row[7] for row in rows))
for s in seeds:print(s,min((v,k) for k,v in scores.items() if k[2]==s))
for x in lr:print(x,'warmdown gain',values(x,.5)-values(x,.75))
print('interaction',(values(1.5,.5)-values(1.5,.75))-(values(1,.5)-values(1,.75)))
fig,ax=plt.subplots(figsize=(9,5.6))
fig.subplots_adjust(left=.12,bottom=.21,right=.96,top=.8)
fig.text(.065,.925,'Matrix learning rate and warmdown',fontsize=20,weight='bold',color='#152943')
fig.text(.065,.861,'Mean development BPB across seeds 42, 43 and 44   /   Lower is better',fontsize=11,color='#455a70')
for y,col,marker in zip(wd,['#cb5724','#3358ae','#008276'],'soD'):
 ax.plot(lr,[values(x,y).mean() for x in lr],label=f'Warmdown {y:g}',color=col,marker=marker,lw=2.4)
ax.set_xticks(lr)
ax.set_xlabel('Matrix learning rate multiplier',labelpad=8)
ax.set_ylabel('Development BPB',labelpad=8)
ax.grid(axis='y',alpha=.22)
ax.spines[['top','right']].set_visible(False)
ax.legend(frameon=False)
fig.text(.065,.045,'Muon + AdamW    /    Weight decay 0.2    /    730 updates and 23,920,640 target tokens per model',fontsize=10,color='#455a70')
fig.savefig('interaction.png',dpi=180)
