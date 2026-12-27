import ast
import math
import operator
from collections import defaultdict

import numpy as np


BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
          ast.Div: operator.truediv, ast.Mod: operator.mod, ast.Pow: operator.pow,
          ast.Gt: operator.gt, ast.Eq: operator.eq, ast.Lt: operator.lt,
          ast.GtE: operator.ge, ast.LtE: operator.le, ast.NotEq: operator.ne}
MATH = {'abs': np.abs, 'min': np.minimum, 'max': np.maximum, 'sqrt': np.sqrt,
        'log': np.log, 'exp': np.exp, 'where': np.where}
STATS = ('count', 'mean', 'low', 'same', 'last')


def numeric(values):
    try:
        return np.array(values, dtype=float)
    except ValueError:
        return np.array(values, dtype=object)


class Program:
    def __init__(self, axes, points, history):
        self.axes = axes
        self.points = points
        self.history = history
        self.n = len(points)
        self.best = min(history, key=lambda h: h['bpb'])
        self.env = dict(zip(axes, map(numeric, zip(*points))))
        self.labels = {str(v) for c in self.env.values() if c.dtype==object for v in c}
        self.env.update(turn=float(len(history)+1), best=self.best['bpb'],
                        previous=history[-1]['bpb'])
        self.cache = {}

    def stat(self, name, fields):
        if not (1 <= len(fields) <= len(self.axes)):
            raise ValueError('give one or more axis names')
        key = name, fields
        if key in self.cache:
            return self.cache[key]
        jj = [self.axes.index(k) for k in fields]
        project = lambda row: tuple(row[j] for j in jj)
        groups = defaultdict(list)
        for h in self.history:
            groups[project(self.points[h['index']])].append(h['bpb'])
        mean = float(np.mean([h['bpb'] for h in self.history]))
        target = project(self.points[(self.best if name == 'same' else self.history[-1])['index']])
        def val(row):
            x = project(row)
            if name in ('same', 'last'):
                return float(x == target)
            items = groups.get(x, [])
            if name == 'count':
                return len(items)
            if not items:
                return mean
            return min(items) if name == 'low' else sum(items)/len(items)
        self.cache[key] = np.fromiter(map(val, self.points), dtype=float)
        return self.cache[key]

    def evaluate(self, raw):
        if not isinstance(raw, str) or len(raw)>550:
            raise ValueError('expression must be at most 550 characters')
        tree = ast.parse(raw.strip(), mode='eval')
        if sum(1 for _ in ast.walk(tree))>170:
            raise ValueError('expression too complex')
        with np.errstate(all='raise'):
            res = self.visit(tree.body)
            if isinstance(res,str) or getattr(res,'dtype',None)==object:
                raise ValueError('score must be numeric')
            score = np.broadcast_to(np.asarray(res,dtype=float),(self.n,))
        if not np.all(np.isfinite(score)):
            raise ValueError('nonfinite ranking')
        return score

    def number(self, node):
        value = self.visit(node)
        if isinstance(value, str) or getattr(value,'dtype',None)==object:
            raise ValueError('categorical fields can only be compared')
        return np.asarray(value,dtype=float)

    def visit(self, a):
        if isinstance(a, ast.Constant):
            if isinstance(a.value, str):
                return a.value
            if type(a.value) in (bool,int,float) and abs(a.value)<=1.e9:
                return float(a.value)
        if isinstance(a, ast.Name) and a.id in self.env:
            return self.env[a.id]
        if isinstance(a, ast.Name) and a.id in self.labels:
            return a.id
        if isinstance(a, ast.Name):
            raise ValueError(f'Unknown name {a.id}. Quote categorical labels as strings.')
        if isinstance(a, ast.IfExp):
            return np.where(self.number(a.test),self.number(a.body),self.number(a.orelse))
        if isinstance(a, ast.BoolOp):
            v=[self.number(k) for k in a.values]
            fn=np.logical_and if isinstance(a.op,ast.And) else np.logical_or
            x=v[0]
            for y in v[1:]:
                x=fn(x,y)
            return x
        if isinstance(a, ast.UnaryOp) and isinstance(a.op,(ast.Not,ast.UAdd,ast.USub)):
            x=self.number(a.operand)
            return np.logical_not(x) if isinstance(a.op,ast.Not) else (-x if isinstance(a.op,ast.USub) else x)
        if isinstance(a,ast.Compare) and len(a.ops)==1 and type(a.ops[0]) in BINARY:
            return BINARY[type(a.ops[0])](self.visit(a.left), self.visit(a.comparators[0]))
        if isinstance(a,ast.Compare) and len(a.ops)==1 and isinstance(a.ops[0],(ast.In,ast.NotIn)):
            x,b=self.visit(a.left),a.comparators[0]
            if isinstance(b,(ast.Tuple,ast.List,ast.Set)):
                choices=[self.visit(k) for k in b.elts]
                if not all(isinstance(v,(str,float)) for v in choices):
                    raise ValueError('membership list must contain literal values')
                is_in=np.isin(x,choices)
            else:
                target=self.visit(b)
                if not isinstance(x,str) or getattr(target,'dtype',None)!=object:
                    raise ValueError("Use field == 'label' for category comparisons")
                is_in=np.array([x in z for z in target])
            return np.logical_not(is_in) if isinstance(a.ops[0],ast.NotIn) else is_in
        if isinstance(a, ast.BinOp) and type(a.op) in BINARY:
            return BINARY[type(a.op)](self.number(a.left),self.number(a.right))
        if isinstance(a,ast.Call) and isinstance(a.func,ast.Name) and not a.keywords:
            kind=a.func.id
            if kind in STATS:
                return self.stat(kind,tuple(x.id if isinstance(x,ast.Name) else x.value if isinstance(x,ast.Constant) else '' for x in a.args))
            if kind in ('min','max') and len(a.args)>=2:
                x=self.number(a.args[0])
                for item in a.args[1:]:
                    x=MATH[kind](x,self.number(item))
                return x
            if kind in MATH and len(a.args)==(3 if kind=='where' else 1):
                return MATH[kind](*(self.number(k) for k in a.args))
            raise ValueError(f'Unsupported call or argument count for {kind}. Use declared math and history functions.')
        raise ValueError('only declared axes, operators and functions are available')


def gp_scores(axes, points, hist):
    obs=np.array([h['index'] for h in hist])
    y=np.array([h['bpb'] for h in hist])
    y=(y-y.mean())/(y.std()+1e-8)
    ks=[]
    for axis,values in zip(axes,zip(*points)):
        a=numeric(values)
        if axis in ('lr','lr_scale','context','vocab_size') and np.all(a>0):
            a=np.log(a)
            ks.append(np.exp(-.5*((a[:,None]-a[obs][None,:])/.36)**2))
        else:
            ks.append((a[:,None]==a[obs][None,:]).astype(float))
    kernel=(sum(ks)+np.prod(ks,axis=0))/(len(ks)+1)
    w=np.linalg.solve(kernel[obs]+np.eye(len(y))*.04,kernel.T)
    return np.sqrt(np.maximum(1-(kernel*w.T).sum(axis=1),1.e-10))-y@w
