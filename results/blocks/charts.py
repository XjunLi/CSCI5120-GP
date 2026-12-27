from pathlib import Path
import csv,statistics as st
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
root=Path(__file__).resolve().parent
folder=root/'runs/blocks-lookup'
def load(file):
 with (folder/file).open() as f:return list(csv.DictReader(f))
g=load('grid.csv')
keys=['kv_heads','window_pattern','mlp','value_gate']
axes=[['1','2','4'],['L','SL','SSSL','SSSSLL'],['relu2','gelu','swiglu'],['learned','constant']]
lookup={tuple(row[k] for k in keys):row for row in g}
def num(row):return float(row['mean_bpb'])
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#183047','axes.labelcolor':'#183047','xtick.color':'#183047','ytick.color':'#183047','axes.spines.top':False,'axes.spines.right':False})
fig,aa=plt.subplots(1,2,figsize=(11,7.7))
fig.subplots_adjust(left=.135,right=.96,wspace=.10,bottom=.17,top=.79)
cmap=LinearSegmentedColormap.from_list('scale',['#105b61','#479790','#ccebe3','#f6f6f4','#ebc7b3','#d58566'])
fig.text(.042,.924,'Which block designs work best in 730 updates?',size=19,weight='bold')
fig.text(.042,.872,'Three-seed mean development BPB   /   Lower is better   /   Both panels use the same color scale',size=11)
for ax,gate,title in zip(aa,axes[3],['Learned value gate','Constant value gate']):
 vals=np.array([[num(lookup[k,w,m,gate]) for m in axes[2]] for k in axes[0] for w in axes[1]])
 ax.imshow(vals,aspect='auto',cmap=cmap,vmin=min(map(num,g)),vmax=max(map(num,g)))
 ax.set_xticks(range(3),['ReLU²','GELU','SwiGLU'])
 ax.set_yticks(range(12),[f'{k} KV  /  {w}' if gate=='learned' else '' for k in axes[0] for w in axes[1]])
 ax.set_title(title,weight='bold',pad=14)
 for (i,j),v in np.ndenumerate(vals):
  ax.text(j,i,f'{v:.5f}',ha='center',va='center',fontsize=10,color='white' if v<min(map(num,g))+.25*(max(map(num,g))-min(map(num,g))) else '#142939',weight='bold' if v==min(map(num,g)) else 'normal')
 for y in [3.5,7.5]:ax.axhline(y,color='white',lw=3)
 for sp in ax.spines.values():sp.set_visible(False)
 ax.tick_params(length=0,pad=7)
fig.text(.043,.074,'Each row fixes KV heads and attention pattern. The learned gate beats its constant counterpart in all 36 paired means.',size=10)
fig.savefig(root/'results/blocks.png',dpi=185)
plt.close(fig)
rows=[]
for k,a,b in [('value_gate','constant','learned'),('mlp','gelu','relu2'),('mlp','swiglu','relu2'),('kv_heads','2','1'),('kv_heads','4','1'),('window_pattern','L','SSSL'),('window_pattern','SL','SSSL'),('window_pattern','SSSSLL','SSSL')]:
 i=keys.index(k);diff=[]
 for config,r in lookup.items():
  if config[i]!=a:continue
  pair=lookup[config[:i]+(b,)+config[i+1:]]
  diff.append([float(r['seed'+str(s)])-float(pair['seed'+str(s)]) for s in (42,43,44)])
 d=np.array(diff)
 rows.append([k,a,b,len(d),sum(d.mean(1)>0),sum(d.ravel()>0),d.size,d.mean(),*d.mean(0)])
with open(root/'results/matched.csv','w') as f:
 w=csv.writer(f);w.writerow('axis A B pairs B_wins_mean B_wins_per_seed total_per_seed mean_A_minus_B seed42 seed43 seed44'.split());w.writerows(rows)
if not (folder/'queries.csv').exists():quit()
q=load('queries.csv')
best=min(float(r['seed42']) for r in g)
fig,axs=plt.subplots(1,2,figsize=(12,5.8),sharey=True)
fig.subplots_adjust(top=.76,bottom=.18,wspace=.12,left=.095,right=.975)
fig.text(.043,.92,'How quickly does each search find a strong architecture?',weight='bold',size=18)
fig.text(.043,.855,'Mean gap to the best seed-42 model across 10 search seeds. Zero means the optimum has been found in every run.',size=10)
for ax,group,label in zip(axs,[['fixed','evolve','uniform','gp_ei','gp_lcb'],['codex','pi','opencode','claude','claw','dsh']],['Search policies','Coding clients with the same Qwen3-4B model']):
 for a,color in zip(group,['#3768a9','#d75028','#08837c','#713a86','#898335','#404952']):
  y=[1000*(st.mean(float(r['best']) for r in q if r['arm']==a and int(r['turn'])==i)-best) for i in range(1,21)]
  ax.plot(range(1,21),y,label=a,color=color,linewidth=2,marker='o',ms=3,markevery=[5,19])
 ax.set_xlabel('Queries');ax.set_title(label,size=11,weight='bold',pad=10);ax.set_xticks([1,6,10,15,20]);ax.set_ylim(bottom=-.2)
 ax.grid(axis='y',alpha=.18);ax.legend(ncol=2,frameon=False,fontsize=9)
axs[0].set_ylabel('Mean simple regret (BPB × 1,000)')
fig.text(.043,.05,'The fixed and adaptive controllers use a Gaussian-process shortlist. The six clients select directly from unqueried codes.',fontsize=10)
fig.savefig(root/'results/search.png',dpi=185)
