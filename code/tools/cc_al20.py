"""CC-AL-20. Bounded AST screening for single-operation snippets and row audits."""
import ast


def audit(train, test, used):
    """Input row IDs for a single preprocessing fit, with complete split manifests."""
    if not train or not test or not used:
        return 'REVIEW'
    a, b, u = map(set, (train, test, used))
    if None in a | b | u:
        return 'REVIEW'
    if a & b or b & u:
        return 'BLOCK'
    return 'PASS' if u <= a else 'REVIEW'


def calls(node):
    return [n for n in ast.walk(node) if isinstance(n, ast.Call)]


def op(call):
    return ast.unparse(call.func).split('.')[-1]


def summaries(tree):
    """Recognize a first-argument median helper and returned CV pipeline."""
    result = {}
    for fn in tree.body:
        if not isinstance(fn, ast.FunctionDef):
            continue
        for ret in fn.body:
            if isinstance(ret, ast.Return) and isinstance(ret.value, ast.Call):
                if op(ret.value) in ('Pipeline', 'ImbPipeline'):
                    result[fn.name] = 'pipeline'
        # Supplementary analysis of loader functions returning a tuple.
        derived = set()
        for stmt in sorted(ast.walk(fn), key=lambda n: getattr(n, 'lineno', 0)):
            if isinstance(stmt, ast.Assign):
                if (any(op(c) == 'fit_transform' for c in calls(stmt.value)) or
                        any(isinstance(n, ast.Name) and n.id in derived
                            for n in ast.walk(stmt.value))):
                    derived.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
            if isinstance(stmt, ast.Return) and isinstance(stmt.value, ast.Tuple):
                if any(isinstance(n, ast.Name) and n.id in derived
                       for n in ast.walk(stmt.value.elts[0])):
                    result[fn.name] = 'fitted_first'
        if not fn.args.args:
            continue
        deps = {fn.args.args[0].arg}
        for stmt in sorted(ast.walk(fn), key=lambda n: getattr(n, 'lineno', 0)):
            if not isinstance(stmt, ast.Assign):
                continue
            refs = {n.id for n in ast.walk(stmt.value) if isinstance(n, ast.Name)}
            if refs & deps:
                deps.update(t.id for t in stmt.targets if isinstance(t, ast.Name))
                if any(op(c) == 'median' for c in calls(stmt.value)):
                    result[fn.name] = 'median'
    for fn in tree.body:
        if isinstance(fn, ast.FunctionDef) and fn.args.args:
            for c in calls(fn):
                if (result.get(op(c)) == 'median' and c.args and
                        ast.unparse(c.args[0]) == fn.args.args[0].arg):
                    result[fn.name] = 'optional'
    return result


def screen(code, helpers='', inter=True):
    """Heuristic only. Assumes conventional sklearn splits and bounded fragments."""
    tree = ast.parse(code)
    known = summaries(ast.parse(helpers + '\n' + code)) if inter else {}
    env = {}
    events = []

    def tags(expr):
        if isinstance(expr, (ast.Name, ast.Attribute)) and ast.unparse(expr) in env:
            return env[ast.unparse(expr)]
        return set().union(*(tags(child) for child in ast.iter_child_nodes(expr)))

    for node in sorted(ast.walk(tree), key=lambda n: getattr(n, 'lineno', 0)):
        if isinstance(node, ast.For):
            if any(op(c) == 'split' for c in calls(node.iter)):
                if any(op(c) == 'split' and c.args and 'fitted' in tags(c.args[0])
                       for c in calls(node.iter)):
                    events.append('BLOCK')
                names = [x.id for x in ast.walk(node.target) if isinstance(x, ast.Name)]
                for name, role in zip(names[-2:], ['train', 'test']):
                    env[name] = {role}
        if not isinstance(node, (ast.Assign, ast.Expr)):
            continue
        value = node.value
        target = node.targets[0] if isinstance(node, ast.Assign) else None
        targets = target.elts if isinstance(target, ast.Tuple) else [target]
        if isinstance(value, ast.Call) and op(value) == 'train_test_split':
            if 'fitted' in tags(value):
                events.append('BLOCK')
            for i, t in enumerate(targets):
                if t is not None:
                    env[ast.unparse(t)] = {('train', 'test')[i % 2]}
            continue
        values = value.elts if isinstance(value, ast.Tuple) else [value]*len(targets)
        updates = {}
        for t, expr in zip(targets, values):
            flags = tags(expr)
            for c in calls(expr):
                kind = known.get(op(c))
                if kind == 'fitted_first' and t is targets[0]:
                    flags.add('fitted')
                if kind == 'pipeline':
                    flags.add('pipeline')
                if op(c) == 'cross_val_score' and c.args and 'pipeline' in tags(c.args[0]):
                    events.append('PASS')
                obj = None
                if op(c) == 'median' and isinstance(c.func, ast.Attribute):
                    obj = c.func.value
                elif c.args and (op(c) in ('fit_transform', 'fit_resample', 'fit')
                                 or kind == 'median' or
                                 (kind == 'optional' and len(c.args) == 1 and not c.keywords)):
                    obj = c.args[0]
                if obj is not None:
                    source = tags(obj)
                    if 'test' in source:
                        events.append('BLOCK')
                    elif 'train' in source:
                        events.append('PASS')
                    else:
                        flags.add('fitted')
                        events.append('REVIEW')
            if isinstance(t, ast.Subscript):
                t = t.value
            if t is not None:
                updates[ast.unparse(t)] = flags
            elif (isinstance(expr, ast.Call) and isinstance(expr.func, ast.Attribute)
                  and any(k.arg == 'inplace' and ast.unparse(k.value) == 'True'
                          for k in expr.keywords)):
                updates[ast.unparse(expr.func.value)] = flags
        env.update(updates)
    if 'BLOCK' in events:
        return 'BLOCK'
    return 'PASS' if events and set(events) == {'PASS'} else 'REVIEW'
