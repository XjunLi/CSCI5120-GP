import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import loop
from policy import Program
from analysis import analyze


class Study(unittest.TestCase):
    def test_program(self):
        p=Program(['a','b'],[('m','1'),('m','2'),('w','1')],[dict(index=0,bpb=2.),dict(index=2,bpb=1.)])
        np.testing.assert_allclose(p.evaluate("same(a) + 2*(a=='w') - mean(b) + b"),[-.5,.5,2.5])
        np.testing.assert_allclose(p.evaluate("count(a,b) + low(a,b)"),[3.,1.5,2.])
        np.testing.assert_allclose(p.evaluate("m in a"),[1.,1.,0.])
        np.testing.assert_allclose(p.evaluate("a in ['m','w']"),[1.,1.,1.])
        np.testing.assert_allclose(p.evaluate("max(0,b,0.3,1.5)"),[1.5,2.,1.5])
        for code in ('open(1)', 'a.__dict__','(lambda:1)()', '1/0', 'exp(1000000)', 'unknown', 'a*10000000', 'mean(garbage)'):
            with self.assertRaises((ValueError,FloatingPointError)):
                p.evaluate(code)

    def test_matched(self):
        calls=[]
        def fake(port,prompt,spec,seed,tokens):
            calls.append(prompt)
            if 'program' in spec:
                n=len(calls)
                return dict(program=f"{n} - count({axis})",width='4',instruction=f'revise {n}',hypothesis='decrease',reflection='changed'),{}
            if 'choice' in spec:
                return dict(choice='1',test='test',prediction='better'),{}
            return dict(last_result='end'),{}
        tables=loop.ROOT/'results/hypothesis_domains'
        with tempfile.TemporaryDirectory() as tmp,patch.object(loop,'ask',fake):
            out=Path(tmp)
            for table in tables.glob('*.json'):
                desc,pts,y=loop.get_table(table)
                axis=desc['axes'][0]
                for arm in ['uniform','gp','rsi','fixed','memory']:
                    loop.run(table,out,arm,102,0)
                    total=len(calls)
                    loop.run(table,out,arm,102,0)
                    self.assertEqual(len(calls),total)
                rows=[json.loads((out/table.stem/'102'/(a+'.json')).read_text())['rows'] for a in ('rsi','fixed','memory')]
                self.assertEqual(len({r[2]['index'] for r in rows}),1)
                self.assertNotEqual(rows[0][3]['program'],rows[1][3]['program'])
                self.assertNotEqual(rows[2][3]['instruction'],rows[1][3]['instruction'])
                self.assertEqual(rows[2][3]['program'],rows[1][3]['program'])
                self.assertEqual(len(set(r['index'] for r in rows[0])),desc['budget'])
                history=rows[0][:3]
                prompt=loop.plan_prompt(loop.describe(desc,pts),history,pts)
                self.assertIn(history[2]['instruction'],prompt)
                self.assertNotIn('provenance',prompt)
                self.assertNotIn(str(y[rows[0][3]['index']]),prompt)
            report=analyze(out,tables,[102])
            self.assertEqual({r['domain'] for r in report['pairs']}, {p.stem for p in tables.glob('*.json')})
            self.assertEqual(len(report['pairs']), len(list(tables.glob('*.json'))))
            self.assertEqual(report['invalid_runs'],[])


if __name__=='__main__':
    unittest.main()
