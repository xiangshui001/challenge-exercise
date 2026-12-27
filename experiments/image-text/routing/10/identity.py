from binding import *

def screened(q,w,gw,j,route,recipient):
    edge=list(edges(q));s=[SRC.index(k) for k in route]
    inputs=[force_edge(r,w,gw,j,t) for r,t in zip(edge,s)]
    recv,other=inputs[recipient],inputs[1-recipient]
    grouped,current,gap=best_middle(q,recv,recipient==0)
    target=other[0][recipient]
    ordered=sorted(grouped,key=grouped.get)
    assert ordered[0]==current
    conflict=current!=target
    def send(mid):
        p=grouped[mid][-1] if mid in grouped else None
        if p is None:return None,None
        triple=direct(p,other[0]) if recipient==0 else direct(other[0],p)
        return p,triple
    candidates=[m for m in ordered if m!=current]
    runner=candidates[0] if candidates and conflict else current
    choices=candidates if candidates and conflict else [current]
    return dict(current=current,target=target,conflict=conflict,runner=runner,rank=ordered.index(target)+1 if target in grouped else 0,
       top=send(current),second=send(runner),identity=send(target),random=[send(a) for a in choices],
       candidate_count=len(ordered),other=other[0])
def main():
    frozen=json.loads((P/'weights.json').read_text());w,gw=np.array(frozen['terminal']),np.array(frozen['geometry'])
    rs=data('chain');known={r['id'] for r in rows('test')}
    groups={'all':np.ones(len(rs),bool),'disjoint':np.array([q['id'] not in known for q in rs])}
    hist={(a['first'],a['method'],a['key']):a for a in table('message_cases')}
    prep={};logs=[]
    for j in [0,1]:
        for mode in ('control','direct','margin','fixed_B','fixed_R'):
            for dest in [0,1]:
                records=[]
                for q in rs:
                    h=hist[ROLE[j],mode,q['key']]
                    rec=screened(q,w,gw,j,h['route'],dest)
                    record=rec['identity'][1]
                    assert (pair(record) if record else '')==h['send_right' if dest==0 else 'send_left']
                    records.append(rec)
                prep[j,mode,dest]=records
    gold=labels('chain',rs);report=[]
    for (j,method,dest),trials in prep.items():
        hdr=dict(first=ROLE[j],method=method,receiving_edge=('left','right')[dest])
        for q,t,g in zip(rs,trials,gold):
            if not t['conflict']:continue
            logs.append(dict(**hdr,key=q['key'],image=q['id'],held_out_image=int(q['id'] not in known),
               current=t['current'],sent=t['target'],runner=t['runner'],sent_rank=t['rank'],candidates=t['candidate_count'],
               exact_second=int(t['second'][1] in g),exact_identity=int(t['identity'][1] in g)))
        for label,keep in groups.items():
            edge=[];total=[];dist=np.array([1.]);changes=0;opportunities=0;agreements=0;sent_runner=0
            for t,g,use in zip(trials,gold,keep):
                if not use:continue
                valid={s[dest:dest+2] for s in g}
                other={s[1-dest:3-dest] for s in g}
                edge.append([t[name][0] in valid for name in ('top','second','identity')])
                total.append([t[name][1] in g for name in ('top','second','identity')])
                chance=np.mean([e[1] in g for e in t['random']])
                dist=np.convolve(dist,[1.-chance,chance])
                if t['conflict']:
                    changes+=1;opportunities+=int(t['other'] in other)
                    sent_runner+=int(t['rank']==2)
                else:agreements+=1
            assert abs(dist.sum()-1)<1e-9
            top,runner,prop=np.array(total).T
            assert np.all(~runner|prop), 'An exact runner-up answer necessarily uses the transmitted identity.'
            report.append(dict(**hdr,group=label,n=int(keep.sum()),conflicts=changes,sender_edge_correct_on_conflicts=opportunities,
                      sent_is_runner=sent_runner,raw=top.sum(),second=runner.sum(),identity=prop.sum(),
                      extra_over_second=(prop&~runner).sum(),expected_random=rnd(np.arange(len(dist))@dist),
                      random_ge_real=rnd(dist[prop.sum():].sum()),receive_original=np.sum(edge,0)[0],
                      receive_second=np.sum(edge,0)[1],receive_identity=np.sum(edge,0)[2]))
    save('identity',report);save('identity_conflicts',logs)
    print('Rank-only and identity-conditioned predictions independently checked.')
if __name__=='__main__':main()
