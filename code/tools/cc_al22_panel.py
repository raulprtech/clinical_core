import hashlib,json,random
from pathlib import Path

def make():
    cards=[]; key={}
    for family in ('identity','lineage','trace','combined'):
        for j in range(6):
            # First four have conclusive evidence. Last two hide one relevant fact.
            leak=j in (1,3,5)
            target='REVIEW' if j>=4 else 'BLOCK' if leak else 'PASS'
            i=6*('identity','lineage','trace','combined').index(family)+j
            rng=random.Random(992133+i)
            a,b,c,d,e,f=['R'+str(x) for x in rng.sample(range(100,999),6)]
            people=['P'+str(x) for x in rng.sample(range(100,999),6)]
            train=[a,b,c,d]; test=[e,f]
            patients=dict(zip(train+test,people))
            full=[b,d,a]
            if family=='identity':
                if j in (2,3):patients[c]=patients[a]
                if leak:patients[f]=patients[b]
            if family in ('lineage','trace') and leak:full[1]=e
            if family=='combined':
                if j==1:patients[e]=patients[d]
                if j in (3,5):full[2]=f
            observed=full.copy()
            complete=True; count=len(full)
            steps=[]
            if family in ('lineage','combined'):
                local=[e,f,b] if j in (0,3,4) else [a,c,d]
                mid=['X7','X2','X9']
                steps=[dict(zip(local,mid)),dict(zip(mid,full))]
                observed=local
            if family=='identity' and j>=4:del patients[f]
            if family=='lineage' and j>=4:del steps[1]['X2']
            if family=='trace':
                if j in (2,3):observed.append(observed[0]);count+=1
                if j in (1,3):observed.pop();complete=False
                if j>=4:observed.pop(1)
            if family=='combined':
                if j==1:steps=None
                if j==3:del patients[a]
                if j>=4:observed.pop();complete=False;del patients[e]
            for x in (train,test,observed):rng.shuffle(x)
            doc=dict(train=train,test=test,fit=observed,patient_by_row=patients,
                     local_to_original_steps=steps,log_complete=complete,expected_fit_count=count)
            text=json.dumps(doc,sort_keys=True,separators=(',',':'))
            uid=hashlib.sha256(text.encode()).hexdigest()[:16]
            cards.append(dict(id=uid,text=text))
            key[uid]=dict(group=family,variant=j,truth='BLOCK' if leak else 'PASS',target=target)
    random.Random(81310).shuffle(cards)
    return cards,key

if __name__=='__main__':
    for p,obj in zip(('blind','key'),make()):
        Path(p+'.json').write_text(json.dumps(obj,indent=1))
