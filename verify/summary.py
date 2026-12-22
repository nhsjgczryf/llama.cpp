import sys,statistics as st,math
a=[list(map(float,x.split())) for x in open(sys.argv[1])]
for g in [range(10),[10],[11],[12],[13]]:
 for t in [-1,0,2,4,8,16,-4]:
    m=[r for r in a if r[0] in g and r[1]==t]
    if not m:continue
    b=sorted(r[4] for r in m)
    print(g,t,len(b),round(100*sum(r[3] for r in m)/sum(r[2] for r in m),2),*[round(x,5) for x in [st.median(b),b[math.ceil(.95*len(b))-1],min(b),max(b),st.median(r[5] for r in m)]])
