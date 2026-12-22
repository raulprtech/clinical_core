"""Narrow static summaries of selected Python statements. Never execute input."""
import ast
import re
import unicodedata
from datetime import datetime


def name(n):
    return ast.unparse(n)


def origins(n):
    if isinstance(n, ast.Name):
        return {n.id}
    if isinstance(n,ast.Attribute) and isinstance(n.value,ast.Name) and n.value.id=='self':
        return {name(n)}
    return set().union(*(origins(c) for c in ast.iter_child_nodes(n)))


def inspect_rows(code):
    tree=ast.parse(code)
    env={}
    events=[]
    incoming={}
    dependencies={}
    sinks={}
    fitted={}
    def derived(x):
        refs=set(origins(x))
        for key in list(refs):
            refs.update(dependencies.get(key,()))
        return refs

    def lineage(x):
        if isinstance(x,ast.Call) and isinstance(x.func,ast.Attribute) and x.func.attr in ('copy','astype'):
            return lineage(x.func.value)
        if isinstance(x,ast.Subscript):
            index=env.get(name(x.slice))
            if index and index[1] in ('train','held'):
                return index
            base=env.get(name(x.value))
            if base and isinstance(x.slice,(ast.Slice,ast.Tuple)):
                return base
        return env.get(name(x), (origins(x) if not isinstance(x,ast.Attribute) else origins(x.value), 'unknown'))
    for node in sorted(ast.walk(tree),key=lambda x:(getattr(x,'lineno',0),getattr(x,'col_offset',0))):
        if isinstance(node,ast.For) and isinstance(node.iter,ast.Call):
            for c in ast.walk(node.iter):
                if isinstance(c,ast.Call) and name(c.func).endswith('.split') and c.args:
                    names=[v.id for v in ast.walk(node.target) if isinstance(v,ast.Name)][-2:]
                    if len(names)==2:
                        for key,role in zip(names,['train','held']):
                            env[key]=(origins(c.args[0]),role)
                        events.append(('split',name(c.args[0]),*names))
        if isinstance(node,ast.Assign):
            value=node.value
            for call in ast.walk(value):
                if isinstance(call,ast.Call) and call.args:
                    incoming[id(call)]=lineage(call.args[0])
            lhs=node.targets[0]
            targets=lhs.elts if isinstance(lhs,(ast.Tuple,ast.List)) else [lhs]
            if isinstance(value,ast.Call) and name(value.func).split('.')[-1]=='train_test_split' and value.args and len(targets)>=2:
                for j,t in enumerate(targets):
                    arg=value.args[min(j//2,len(value.args)-1)]
                    env[name(t)]=(lineage(arg)[0],('train','held')[j%2])
                sinks[len(events)]=derived(value.args[0])
                events.append(('split',name(value.args[0]),name(targets[0]),name(targets[1])))
                continue
            values=value.elts if isinstance(value,ast.Tuple) else [value]*len(targets)
            for t,v in zip(targets,values):
                if isinstance(t,ast.Name):
                    dependencies[t.id]=derived(v)
                if not isinstance(t,ast.Subscript):
                    env[name(t)]=lineage(v)
        if isinstance(node,ast.Call):
            op=name(node.func).split('.')[-1]
            if op=='cross_val_score' and len(node.args)>1:
                events.append(('cv',name(node.args[0]),name(node.args[1]),'fold'))
            if op in ('fit_transform','fit_resample','fit','median','mean','compute_imputation_medians','prepare_diabetes_features'):
                obj=node.func.value if op in ('median','mean') and isinstance(node.func,ast.Attribute) else node.args[0] if node.args else None
                if obj is None: continue
                if op=='prepare_diabetes_features' and len(node.args)>1:continue
                src,role=incoming.get(id(node),lineage(obj)) if op not in ('median','mean') else lineage(obj)
                if role=='unknown' and isinstance(obj,ast.Subscript) and name(obj.value) in env:
                    src,_=env[name(obj.value)]
                fitted[len(events)]=derived(obj)
                label='opaque' if op=='prepare_diabetes_features' else op
                events.append((label,name(obj),role,','.join(sorted(src))))
    for j,inputs in fitted.items():
        op,x,role,src=events[j]
        # Only note a shared symbol. This is not proof of row membership.
        if role=='unknown' and any(k>j and inputs & refs for k,refs in sinks.items()):
            events[j]=(op,x,'shared',src)
    return events


def card(code,lang):
    es=lang=='es'
    role={'shared':('shares a reference with the later split input, exact rows unknown','comparte una referencia con la entrada de la división posterior, filas exactas desconocidas'),'unknown':('unresolved','sin resolver'),'held':('held out','reservadas'),'train':('training subset','subconjunto de entrenamiento')}
    lines=[]
    for op,x,y,z in inspect_rows(code):
        if op=='split':
            line=f'División de {x}: entrenamiento {y}, reserva {z}.' if es else f'Split of {x}: training {y}, held out {z}.'
        elif op=='cv':
            line=f'Validación cruzada de {x} en {y}. Ajuste por pliegue.' if es else f'Cross-validation of {x} on {y}. Fit within each fold.'
        else:
            line=(f'{op} sobre {x}. Filas: {role[y][1]}. Referencias: {z}.' if es else f'{op} on {x}. Rows: {role[y][0]}. References: {z}.')
        lines.append(line)
    return ('Orden de operaciones observado. ' if es else 'Observed operation order. ')+' '.join(lines)


def normalize(value):
    key=unicodedata.normalize('NFKD',value.strip().lower()).encode('ascii','ignore').decode()
    return re.sub(r'[^a-z0-9]+','_',key).strip('_')


def timepoint(x):
    stamp=datetime.fromisoformat(x)
    if stamp.utcoffset() is None:
        raise ValueError('timezone required')
    return stamp


def timeline(rows):
    """Latest availability and survival window per declared prediction."""
    issues=set()
    if not rows: return 'REVIEW'
    for row in rows:
        try:
            cutoff=timepoint(row['prediction'])
            if timepoint(row['available'])>cutoff:
                return 'BLOCK'
            if row.get('survival'):
                start=timepoint(row['start'])
                end=timepoint(row['end'])
                if not start<=cutoff<end:
                    issues.add('window')
                elif timepoint(row['exit'])<=cutoff:
                    return 'BLOCK'
        except (TypeError,KeyError,ValueError,AttributeError):
            issues.add('missing')
    return 'REVIEW' if issues else 'PASS'


def identities(rows):
    """Explicit participant/sample links only. No matching by name."""
    parent={}
    def root(v):
        while v!=parent.setdefault(v,v):
            v=parent[v]
        return v
    seen=[]
    missing=not rows
    for row in rows:
        r={normalize(k):str(v).strip() if v is not None else '' for k,v in row.items()}
        def select(*keys):
            return {r[k] for k in keys if r.get(k,'').lower() not in ('','nan','unknown','none','null','na')}
        persons=select('patient_id','id_paciente','paciente','participant_id')
        # Keep unlike namespaces separate except explicit row links.
        nodes=[('person',v) for v in persons]
        for family,keys in [('study',('study_uid','uid_estudio')),('digest',('sha256',)),('image',('image_uid',))]:
            nodes.extend((family,v) for v in select(*keys))
        role=normalize(r.get('split') or r.get('particion',''))
        role={'entrenamiento':'train','prueba':'test','validacion':'val','validation':'val','heldout':'test'}.get(role,role)
        if len(persons)!=1 or role not in ('train','test','val'):missing=True
        if not nodes:continue
        for v in nodes[1:]:parent[root(v)]=root(nodes[0])
        if role in ('train','test','val'):seen.append((nodes[0],role))
    groups={}
    for v,r in seen:groups.setdefault(root(v),set()).add(r)
    if any(len(x)>1 for x in groups.values()):return 'BLOCK'
    return 'REVIEW' if missing or len({r for v,r in seen})<2 else 'NO_OBSERVED_CROSSING'
