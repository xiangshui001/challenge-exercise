from v3 import *
# Extension: progressive entropy scheduling in four waves, fixed decision threshold.
def main():
 seed=int(sys.argv[1]);sig=float(sys.argv[2]);rho=float(sys.argv[3]) if len(sys.argv)>3 else 0.;cases=make_cases(seed);raw=[];start=time.time()
 for idx,(name,s,q,y) in enumerate(cases):
  obs_seed=seed*100000+idx//2 if name.startswith('chain') else seed*100000+idx
  e=Engine(q,s,np.random.default_rng(obs_seed),sig,rho);R=e.R;rng=np.random.default_rng(seed*10000+idx);rng.random((128,R));U=rng.random((512,R));c=np.ones(R,int);result={'group':name,'label':bool(y),'index':idx,'rows':R}
  for frac in [.5,1.,1.5,2.]:
   target=int(np.ceil(R*frac));left=target-int(c.sum()-R)
   for k in [(left+1)//2,left-(left+1)//2]:
    if k==0:continue
    p=e.probs(c);rank=-(p*np.log(np.maximum(p,1e-30))).sum(1)/np.sqrt(c);rank[c>=4]=-np.inf;ii=np.argsort(-rank,kind='stable')[:k];assert np.all(c[ii]<4);c[ii]+=1
   result[str(frac)]=float(e.estimate(e.probs(c),U));result[str(frac)+'_reads']=int(c.sum()-R)
  raw.append(result)
 (P/f'ladder_{seed}_{sig}_{rho}.json').write_text(json.dumps(raw));print(seed,sig,rho,round(time.time()-start,1),flush=True)
if __name__=='__main__':main()
