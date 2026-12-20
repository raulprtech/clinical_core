"""No patient data in output. Narrow checks only; does not approve execution."""
from collections import Counter,defaultdict
from itertools import combinations
from pathlib import Path
import math,operator,json,hashlib,csv,re,sys

def require(ok,msg):
 if not ok:raise ValueError(msg)
def pid(x):
 s=str(x).strip().upper()
 require(s not in ('','NONE','NAN','<NA>'),'missing identifier')
 if s.startswith('TCGA-'):
  require(re.fullmatch(r'TCGA-[A-Z0-9]{2}-[A-Z0-9]{4}(-.*)?',s),'malformed barcode')
  return s[:12]
 return s

def check_split(ids,train,heldout,validation=None):
 people=list(map(pid,ids));n=len(people)
 require(len(set(people))==n,'multiple rows per person in one-row protocol')
 groups=[train,heldout]+([] if validation is None else [validation])
 seen=set()
 for group in groups:
  idx=[operator.index(i) for i in group]
  require(len(idx)>0 and all(0<=i<n for i in idx),'empty or invalid partition')
  require(not seen.intersection(idx) and len(idx)==len(set(idx)),'partition overlap')
  seen.update(idx)
 require(len(seen)==n,'missing assignment')
def outcome(row):
 t=float(row['survival_days']);e=float(row['event'])
 require(math.isfinite(t) and t>0 and e in (0,1),'invalid outcome')
 return t,int(e)
def unique(rows):
 d={pid(v['case_id']):outcome(v) for v in rows}
 require(len(d)==len(rows) and len(rows)>0,'missing or duplicate participant')
 return d
def cindex(rows,col):
 score=0;n=0
 for a,b in combinations(rows,2):
  ta,ea=outcome(a);tb,eb=outcome(b)
  if ta==tb and ea==eb:continue
  if ta>tb or (ta==tb and not ea):a,b,ea=b,a,eb
  if not ea:continue
  x,y=float(a[col]),float(b[col])
  score+=(x>y)+.5*(x==y);n+=1
 require(n>0,'no comparable pairs')
 return score/n
def audit(cohort,splits,preds,metrics,expected_seeds,validation,risks):
 people=unique(cohort)
 exp=set(map(int,expected_seeds))
 require(len(exp)==len(expected_seeds)>0,'duplicate or missing requested seed')
 for data in (splits,preds,metrics):require({int(x['seed']) for x in data}==exp,'inconsistent seeds')
 require(len(metrics)==len(exp),'duplicate summary')
 output=[];visits=Counter()
 for m in metrics:
  seed=int(m['seed']);subset=lambda data:[r for r in data if int(r['seed'])==seed]
  a=subset(splits);b=subset(preds)
  require(unique(a)==people,'outcome or cohort mismatch')
  groups=defaultdict(list)
  for r in a:groups[r['partition']].append(r)
  require(set(groups)==({'train','heldout','validation'} if validation else {'train','heldout'}),'partitions')
  for name,g in groups.items():
   require(int(m['n_'+name])==len(g) and int(m['events_'+name])==sum(outcome(r)[1] for r in g),'summary count mismatch')
  require(unique(b)==unique(groups['heldout']),'scored participants differ from holdout')
  visits.update(pid(x['case_id']) for x in b)
  require(all(math.isfinite(float(r[k])) for r in b for k in risks),'invalid score')
  delta={}
  for k in risks:
   col='cindex_'+k[5:]
   delta[col]=abs(cindex(b,k)-float(m[col]))
   require(delta[col]<=1e-8,'C-index mismatch '+col)
  output.append(dict(seed=seed,n={k:len(v) for k,v in groups.items()},scores=len(delta),max_error=max(delta.values())))
 return dict(cohort=len(people),seeds=output,predictions=len(preds),unique_heldout=len(visits),repeated=sum(i>1 for i in visits.values()),status='CHECKS_PASSED')
def records(folder):
 return [list(csv.DictReader((Path(folder)/f).open(encoding='utf-8-sig'))) for f in ('cohort_common.csv','splits.csv','heldout_predictions.csv','per_seed_metrics.csv')]
def verify_run(folder,kind,seeds):
 require(kind in ('vision','fusion'),'unknown task')
 keys=['risk_'+k for k in (['stunet','resnet18_2p5d'] if kind=='vision' else ['tabular','text','vision','late_equal','late_tuned_simplex'])]
 return audit(*records(folder),seeds,kind=='vision',keys)
if __name__=='__main__':
 print(json.dumps(verify_run(sys.argv[1],sys.argv[2],[int(v) for v in sys.argv[3:]]),indent=2))
