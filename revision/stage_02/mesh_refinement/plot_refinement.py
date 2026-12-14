"""From repo root: python plot_refinement.py input.csv original.pdf mesh_runs output_dir
Requires PyMuPDF. Uses only completed Stage 2 solves, never generates FEM data.
Use --diagnostic for the published successive shifts. The reference mode requires both finer solves.
"""
import argparse,csv,itertools,json,math,sqlite3
from pathlib import Path
import pymupdf as pdf
p=argparse.ArgumentParser(description=__doc__)
for name in ['csv','pdf','runs','out']:p.add_argument(name,type=Path)
p.add_argument('--diagnostic',action='store_true')
a=p.parse_args()
a.out.mkdir(exist_ok=True,parents=True)
ids=(937,8395)
levels=(.100,.050,.025,.0125,.00625,.003125)
if a.diagnostic: levels=levels[:-1]
labels=['0.100','0.050','0.025','0.0125','0.00625']
def match(ref,xyz):
    if len(xyz)!=3 or len(ref)!=3:raise ValueError('Three minima required')
    scores=sorted((sum(math.dist(u,v) for u,v in zip(ref,perm)),perm)
                  for perm in itertools.permutations(xyz))
    if scores[0][0]==scores[1][0]:raise ValueError('Ambiguous assignment')
    return scores[0][1]
def diff(x,y):
    if y is None:return ('','','')
    dx,dy=[(u-v)*1000 for u,v in zip(x,y)]
    return dx,dy,math.hypot(dx,dy)
dbpath=Path('revision/stage_02/checkpoints/stage02.sqlite').resolve()
db=sqlite3.connect(dbpath.as_uri()+'?immutable=1',uri=True)
with a.csv.open(encoding='utf-8-sig') as f:raw=list(csv.DictReader(f))
assert len(raw)==24
rows=[]
series=[]
for sid in ids:
    old=[r for r in raw if int(r['sample_id'])==sid]
    name=old[0]['configuration']
    xy={};data={}
    for h in levels[:4]:
        group=sorted([r for r in old if float(r['mesh_mm'])==h],key=lambda r:int(r['minimum']))
        assert [int(r['minimum']) for r in group]==[1,2,3]
        orig=[(float(r['x_mm']),float(r['y_mm'])) for r in group]
        records=db.execute("select result_json from tasks where experiment_id in ('exp_b_mesh_conv','exp_c_fine_mesh') and config_id=? and mesh_mm=? and state='completed'",(str(sid),h)).fetchall()
        assert len(records)==1
        data[h]=json.loads(records[0][0])
        coords=[(1000*x,1000*y) for x,y in data[h]['in_phase']['minima_m']]
        xy[h]=match(orig,coords)
        assert max(math.dist(u,v) for u,v in zip(orig,xy[h]))<1e-10
    for h in levels[4:]:
        f=a.runs/f'{sid}_{h}_result.json'
        if not f.exists():
            raise SystemExit(f'Missing required result {f}')
        packet=json.loads(f.read_text())
        if not packet['ok'] or packet['result']['status']!='accepted':
            raise SystemExit(f'Unaccepted case {f}')
        cfg=json.loads((a.runs/f'{sid}_{h}_input.json').read_text())
        assert cfg['sample_id']==sid and cfg['h_mm']==h
        data[h]=packet['result']
        assert data[h]['solver_method']=='amg_cg'
        xy[h]=match(xy[.0125],[(1000*x,1000*y) for x,y in data[h]['in_phase']['minima_m']])
    if not a.diagnostic:
        for h in xy:
            mapped=match(xy[.003125],xy[h])
            if h>=.0125:assert mapped==xy[h]
            xy[h]=mapped
    plot=[[],[],[]]
    for j,h in enumerate(xy):
        finer=levels[j+1] if j+1<len(xy) else None
        ref=xy.get(.003125)
        r=data[h]
        for k,pos in enumerate(xy[h]):
            d=diff(pos,ref[k] if ref else None)
            nextd=diff(pos,xy[finer][k] if finer else None)
            if finer:
                assert match(xy[h],xy[finer])==xy[finer]
                plot[k].append(nextd[-1] if a.diagnostic else d[-1])
            rows.append([sid,name,h,k+1,*pos,*d,finer,*nextd,r['node_count'],r['triangle_count'],r['solver_method'],r['in_phase']['relative_free_residual'],r['in_phase']['boundary_error_v']])
    series.append(plot)
db.close()
stem='fig_supp_mesh_refinement_'+('successive' if a.diagnostic else 'v3')
with (a.out/(stem+'.csv')).open('w',newline='',encoding='utf-8') as f:
    w=csv.writer(f)
    w.writerow('sample_id configuration mesh_mm minimum x_mm y_mm dx_from_ref_um dy_from_ref_um distance_from_ref_um next_h_mm dx_h_minus_next_um dy_h_minus_next_um distance_to_next_um nodes triangles solver relative_free_residual boundary_error_V'.split())
    w.writerows(rows)

# Preserve the original axes, legend, embedded STIX fonts and marker XObjects.
doc=pdf.open(a.pdf)
page=doc[0]
stream=page.read_contents()
assert len(page.get_contents())==1 and not page.get_images()
def text(x,y,s):
    encoded=s.encode('utf-16-be').hex()
    return f'q 1 0 0 1 {x:.7f} {y:.7f} cm BT /F1 10 Tf 0 0 Td <{encoded}> Tj ET Q\n'.encode()
def update(s,i,ys):
    left=[38.16375,249.9351886494][i]
    width,height,bottom=176.6749582025,129.8137212203,49.0216
    top=bottom+height
    n=len(ys[0])
    assert n in (3,4,5) and (a.diagnostic or n==5)
    x=[left+15.929709+j*(width-31.859418)/(n-1) for j in range(n)]
    ymax=[4.,21.][i]
    step=[1.,5.][i]
    peak=max(map(max,ys))
    if i==1 and 21*.88 < peak <= 28:
        ymax,step=32.5,5.
    elif peak>ymax*.88:
        # The original subset of STIX General does not include the digit 8.
        step=next(k for k in [1,2,3,5,10,15,25,30,50,100] if k*4>=peak*1.16
                  and all('8' not in str(k*j) for j in range(5)))
        ymax=step*4
    begin=s.index([b'38.16375 49.0216 m',b'249.935189 49.0216 m'][i])
    start=s.index(b'/A2 gs 0 g 1 j 0.8 w 0 G 0 g\n',begin)
    xlabel=s.index([b'q\n1 0 -0 1 69.501',b'q\n1 0 -0 1 281.27'][i],start)
    ystart=s.index(b'Q q ',xlabel)
    lines=s.rindex(b'Q q ',ystart,s.index(b'1.45 w 0.1294117647',ystart))
    end=s.index(b'Q q /A2 gs 2 J 0.8 w 0 G /DeviceRGB cs',lines)
    ylabel=s[s.index(b'q\n0 1 -1 0 19.16375',ystart):lines] if not i else b''
    ticks=b'/A2 gs 0 g 1 j 0.8 w 0 G 0 g\n'
    for xx,label in zip(x,labels):
        ticks+=f'0.8 w {xx:.7f} {bottom} m {xx:.7f} {bottom-3.5} l B 1 w\n'.encode()
        ticks+=text(xx-(5*len(label)-2.5)/2,35.193475,label)
    grid=b''
    for j in range(int(ymax/step)+1):
        val=j*step
        yy=bottom+height*val/ymax
        label=f'{val:g}'
        grid+=f'Q q {left} {bottom} {width} {height} re W n /A5 gs 2 J 1 j 0.8 w 0.6901960784 G {left} {yy} m {left+width} {yy} l S\nQ q /A2 gs 0 g 1 j 0.8 w 0 G 0 g {left} {yy} m {left-3.5} {yy} l B 1 w\n'.encode()
        grid+=text(left-7-5*len(label),yy-3.4140625,label)
    paths=b''
    chunks=s[lines:end].split(b'Q q ')[1:]
    assert len(chunks)==3
    for k,(chunk,yvals) in enumerate(zip(chunks,ys)):
        prefix=chunk[:chunk.index(b'/DeviceRGB cs\n')+len(b'/DeviceRGB cs\n')]
        marker=chunk[chunk.index(b'\nS\n'):chunk.index(b'\nq\n1 0 0 1')]
        paths+=b'Q q '+prefix
        pts=[(xx,bottom+height*val/ymax) for xx,val in zip(x,yvals)]
        for j,(xx,yy) in enumerate(pts):
            paths+=f'{xx:.7f} {yy:.7f} {"l" if j else "m"}\n'.encode()
        paths+=marker+b'\n'
        for xx,yy in pts:
            paths+=f'q 1 0 0 1 {xx:.7f} {yy:.7f} cm /M{3*i+k} Do Q\n'.encode()
    return s[:start]+ticks+s[xlabel:ystart]+grid+ylabel+paths+s[end:]
for i,ys in enumerate(series):stream=update(stream,i,ys)
doc.update_stream(page.get_contents()[0],stream)
doc.save(a.out/(stem+'.pdf'),deflate=True)
with pdf.open(a.out/(stem+'.pdf')) as check:
    assert not check[0].get_images()
    for box in (pdf.Rect(0,0,515,196),pdf.Rect(0,382,515,400)):
        with pdf.open(a.pdf) as orig:
            assert orig[0].get_pixmap(clip=box,dpi=180).samples==check[0].get_pixmap(clip=box,dpi=180).samples
    check[0].get_pixmap(dpi=240).save(a.out/(stem+'.png'))
print(stem,len(rows),'rows')
