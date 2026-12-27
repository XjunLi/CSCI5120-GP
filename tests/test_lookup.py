import tempfile
import unittest
from pathlib import Path

import torch

from lab.lookup_space import FAMILIES, TARGET, plan
from lab.lookup_train import batches, schedule
from lab.protocol import baseline, PROFILES, write, identity
from lookup import claim, register


class LookupTests(unittest.TestCase):
    def test_cells(self):
        rows = plan()
        self.assertEqual(len({identity(x["config"]) for x in rows}),len(rows))
        self.assertEqual(TARGET,1000)
        for n in (100,1000):
            for family in FAMILIES:
                self.assertEqual(sum(r["config"]["optimizer"]==family for r in rows[:n]), n//5)
        for i in range(0,TARGET,5):
            group=rows[i:i+5]
            self.assertEqual({x["config"]["optimizer"] for x in group},set(FAMILIES))
            self.assertEqual(len({(r["recipe"],r["config"]["matrix_lr_scale"]) for r in group}),1)
        self.assertEqual(rows[0]["config"]["matrix_lr"],0.04)
        self.assertEqual(len({(r["recipe"],r["config"]["matrix_lr_scale"]) for r in rows[:TARGET]}),200)

    def test_baseline_sample_stream(self):
        ids=torch.arange(4096,dtype=torch.int32)
        spec=PROFILES["smoke"]
        ctx=baseline("smoke")["context"]
        b=spec["micro_tokens"]//ctx
        gen=torch.Generator().manual_seed(43)
        data,_=batches(ids,"smoke",torch.device("cpu"))
        for batch in data.flatten(0,1):
            starts=torch.randint(len(ids)-ctx,(b,1),generator=gen)
            self.assertTrue(torch.equal(batch,ids[starts+torch.arange(ctx+1)]))
        cfg=plan()[0]["config"]
        for step in range(730):
            self.assertEqual(schedule(step,730,0.5,cfg),min(1.0,(1-step/730)/0.5))

    def test_claims_and_failure_replacement(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            register(root,{"id":1})
            with self.assertRaises(ValueError):
                register(root,{"id":2})
            rows=plan()
            first,l1=claim(root,rows,5)
            second,l2=claim(root,rows,5)
            self.assertEqual((first["index"],second["index"]),(0,1))
            l1.release()
            l2.release()
            for i in range(5):
                write(root/"rows"/f"{i:04d}.json",{})
            self.assertEqual(claim(root,rows,5),(None,None))
            (root/"rows"/"0000.failed").touch()
            substitute,lock=claim(root,rows,5)
            self.assertTrue(substitute["reserve"])
            self.assertEqual(substitute["config"]["optimizer"],first["config"]["optimizer"])
            lock.release()
