# Reads an ASCII PLY, removes degenerate/duplicate faces, keeps the largest component, fills every
# boundary loop with a fan from its centroid, orients consistently outward, writes ASCII PLY, and
# prints the closedness checks. Usage: python3 -I mesh_repair.py in.ply out.ply
import sys, math
from collections import defaultdict, Counter
def read(p):
    L=open(p).read().split('\n'); nv=nf=0; i=0
    while L[i].strip()!='end_header':
        t=L[i].split()
        if t[:2]==['element','vertex']: nv=int(t[2])
        if t[:2]==['element','face']: nf=int(t[2])
        i+=1
    i+=1; V=[tuple(map(float,L[i+k].split()[:3])) for k in range(nv)]
    F=[tuple(map(int,L[i+nv+k].split()[1:4])) for k in range(nf)]
    return V,F
def stats(V,F,label):
    ec=Counter()
    for a,b,c in F:
        for e in ((a,b),(b,c),(c,a)): ec[(min(e),max(e))]+=1
    hist=Counter(ec.values())
    # directed edge consistency
    de=Counter()
    for a,b,c in F:
        for e in ((a,b),(b,c),(c,a)): de[e]+=1
    inconsistent=sum(1 for e,n in de.items() if n>1 or (e[1],e[0]) not in de)
    vol=sum(V[a][0]*(V[b][1]*V[c][2]-V[b][2]*V[c][1])-V[a][1]*(V[b][0]*V[c][2]-V[b][2]*V[c][0])+V[a][2]*(V[b][0]*V[c][1]-V[b][1]*V[c][0]) for a,b,c in F)/6
    print(f'{label}: {len(V)} verts, {len(F)} tris, edges by face count {dict(sorted(hist.items()))}, '
          f'directed-edge mismatches {inconsistent}, components {len(comps(F))}, volume {vol*1e6:.1f} cm^3')
def comps(F):
    p={}
    def f(x):
        p.setdefault(x,x)
        while p[x]!=x: p[x]=p[p[x]]; x=p[x]
        return x
    for t in F:
        for k in (1,2): p[f(t[0])]=f(t[k])
    g=defaultdict(list)
    for i,t in enumerate(F): g[f(t[0])].append(i)
    return list(g.values())
V,F=read(sys.argv[1])
stats(V,F,'scan')
# degenerate and duplicate faces
seen=set(); G=[]
for t in F:
    if len(set(t))<3: continue
    k=tuple(sorted(t))
    if k in seen: continue
    seen.add(k); G.append(t)
F=G
big=max(comps(F),key=len); F=[F[i] for i in big]
# boundary loops from directed boundary edges
de=set()
for a,b,c in F: de|={(a,b),(b,c),(c,a)}
bnd={a:b for (a,b) in de if (b,a) not in de}
loops=[]; used=set()
for s in list(bnd):
    if s in used: continue
    loop=[s]; used.add(s); x=bnd[s]
    while x!=s:
        loop.append(x); used.add(x); x=bnd[x]
    loops.append(loop)
print('holes (boundary loops):',len(loops),'sizes',sorted(len(l) for l in loops))
for loop in loops:
    c=tuple(sum(V[i][k] for i in loop)/len(loop) for k in range(3)); ci=len(V); V.append(c)
    # boundary edge a->b belongs to a face traversing a->b; the fill must traverse b->a
    for i in range(len(loop)):
        a,b=loop[i],loop[(i+1)%len(loop)]
        F.append((b,a,ci))
# drop unused vertices
used=sorted(set(i for t in F for i in t)); remap={v:i for i,v in enumerate(used)}
V=[V[i] for i in used]; F=[tuple(remap[i] for i in t) for t in F]
vol=sum(V[a][0]*(V[b][1]*V[c][2]-V[b][2]*V[c][1])-V[a][1]*(V[b][0]*V[c][2]-V[b][2]*V[c][0])+V[a][2]*(V[b][0]*V[c][1]-V[b][1]*V[c][0]) for a,b,c in F)
if vol<0: F=[(a,c,b) for a,b,c in F]
stats(V,F,'closed')
with open(sys.argv[2],'w') as o:
    o.write(f'ply\nformat ascii 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n')
    for v in V: o.write('%.7g %.7g %.7g\n'%v)
    for t in F: o.write('3 %d %d %d\n'%t)
