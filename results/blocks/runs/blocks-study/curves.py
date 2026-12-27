import json, time,sys
from pathlib import Path
from html import escape
from statistics import mean
root=Path(__file__).resolve().parent
def render(src,folder):
    data={}
    md=['# Blocks search · development split','', 'Each curve follows the best eligible model after each round. Lower BPB is better.','']
    for s in [42,43,44]:
        run=src/f'blocks-{s}'
        base=json.loads((run/'baseline.json').read_text())
        for a in ('fixed','adaptive'):
            md.extend([f'## Seed {s} · {a}','',f'Baseline {base["val_bpb"]:.6f} BPB',''])
            curve=[base['val_bpb']]
            for i in range(1,7):
                d=json.loads((run/a/f'trial-{i:02}.json').read_text())
                p=d.get('proposal',{})
                curve.append(d['val_bpb'] if d['kept'] else curve[-1])
                result=f"{d['val_bpb']:.6f} BPB" if d['status']=='ok' else d['status']
                md.extend([f"{i}. From round {d['parent_round']} · {json.dumps(p.get('change',{}))} · {p.get('prediction','invalid')} · {result} · {'kept' if d['kept'] else 'rejected'}",f"   {escape(p.get('hypothesis',d.get('reason','')))}",''])
            data[s,a]=curve
    svg=['<svg xmlns="http://www.w3.org/2000/svg" width="1200" height="420" viewBox="0 0 1200 420"><rect width="1200" height="420" fill="white"/><g font-family="Arial,sans-serif" fill="#163248"><text x="32" y="39" font-size="24" font-weight="bold">Blocks · best development BPB by round</text><text x="32" y="65">Round 0 is the shared baseline. Lower is better.</text>']
    lo=min(min(c) for c in data.values())-.0005
    hi=max(max(c) for c in data.values())+.0005
    for j,s in enumerate([42,43,44]):
        x=94+393*j
        svg.append(f'<text x="{x}" y="110" font-weight="bold">Seed {s}</text>')
        for k in range(5):
            y=138+52*k
            v=hi-(hi-lo)*k/4
            svg.append(f'<text x="{x-9}" y="{y+5}" text-anchor="end" font-size="13">{v:.5f}</text><path d="M{x} {y}h276" stroke="#dae4eb"/>')
        for i in range(7):svg.append(f'<text x="{x+46*i}" y="372" text-anchor="middle" font-size="13">{i}</text>')
        for a,col,dash in [('fixed','#2157ae','none'),('adaptive','#be4b1b','7 4')]:
            pts=' '.join(f'{x+46*i},{138+208*(hi-v)/(hi-lo)}' for i,v in enumerate(data[s,a]))
            svg.append(f'<polyline fill="none" stroke="{col}" stroke-width="3" stroke-dasharray="{dash}" points="{pts}"/>')
            if not j: svg.append(f'<text x="{865+130*(a=="adaptive")}" y="43" fill="{col}" font-weight="bold">{a}</text>')
    (folder/'curves.svg').write_text(''.join(svg)+'</g></svg>')
    (folder/'hypotheses.md').write_text('\n'.join(md))
if __name__=='__main__':
    while not (root/'dev.csv').exists(): time.sleep(60)
    render(root.parent,root)
