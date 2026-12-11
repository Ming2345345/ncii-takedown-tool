import json, sys, numpy as np
d=json.load(open(sys.argv[1])); R=d['rows']
print(len(R), 'queries', len(d['bases']), 'bases')
for tag in 'AB':
    print(tag,'recall',round(np.mean([r[tag+'_own']>=24 for r in R]),4),'max other',max(r[tag+'_other_max'] for r in R),'ext med ms',round(float(np.median([r[tag+'_ext_ms'] for r in R])),1))
tfs=list(dict.fromkeys(r['tf'] for r in R))
for t in tfs:
    rr=[r for r in R if r['tf']==t]; print(t, *(f"{tag} {np.mean([r[tag+'_own']>=24 for r in rr]):.2f}" for tag in 'AB'))
for lo,hi in ((3000,3500),(3500,4001)):
    rr=[r for r in R if lo<=r['size']<hi]; print(lo,hi,len(rr),*(f"{tag} {np.mean([r[tag+'_own']>=24 for r in rr]):.3f}" for tag in 'AB'))
print('only A hit',sum(r['A_own']>=24 and r['B_own']<24 for r in R),'only B',sum(r['B_own']>=24 and r['A_own']<24 for r in R))
