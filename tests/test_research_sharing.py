import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from lab.corpus import corpus
from lab.harness import brief, candidate
from lab.protocol import baseline, PROFILES
from lab.sharing import (TIES, SPACE, configurations, parameter_count, sources, canonical)
from lab.trainer import build_model, evaluate, optimizer_for, train, training_device


class SharingTests(unittest.TestCase):
    def test_full_space_and_neighbors(self):
        all_configs = list(configurations())
        self.assertEqual(len(all_configs), 160)
        seen = set()
        for c in all_configs:
            ids = sources(c)
            self.assertTrue(all(i % 2 == j % 2 for i, j in enumerate(ids)))
            signature = tuple(tuple((j if c[k] else i) for i, j in enumerate(ids)
                                    if k != 'share_values' or i % 2) for k in TIES)
            self.assertNotIn(signature, seen)
            seen.add(signature)
            parent = baseline('team', 'depth_plus') | c
            spec = dict(track='depth_plus', profile='team', seed=42, agent='local', model='fixture')
            state = brief(spec, dict(round=0, val_bpb=2., config=parent), [])
            offers = state['allowed_changes']
            self.assertGreaterEqual(sum(map(len, offers.values())), 7)
            self.assertEqual(state['training_budget']['tokens'], 23920640)
            for key, levels in SPACE.items():
                self.assertEqual(offers.get(key, []),
                                 [v for v in levels if v != c[key] and canonical(c | {key:v})])
            if c['repeats'] == 1:
                self.assertEqual(set(offers), {'unique_layers','repeats'})
        self.assertEqual(len(seen), 160)

    def test_action_and_rule(self):
        config = baseline('team', 'depth_plus')
        spec = dict(track='depth_plus', profile='team', seed=42, agent='local', model='fixture')
        base = dict(round=0, val_bpb=2., config=config)
        state = brief(spec, base, [])
        self.assertEqual(set(state['allowed_changes']), set(SPACE))
        self.assertEqual(state['sharing']['parameters'], 9175184)
        proposal = dict(round=1, change={'share_mlp':False}, prediction='lower_bpb',
                        hypothesis='share_mlp different transforms can specialize per pass.')
        result = candidate(proposal, state)
        self.assertFalse(result['share_mlp'])
        with self.assertRaises(ValueError):
            candidate(proposal | {'change':{'share_mlp':0}}, state)
        history = [dict(round=1, proposal=proposal, kept=True, config=result,
                        val_bpb=1.9, next_policy=state['policy'])]
        nxt = brief(spec, base, history)
        self.assertIn('focus:share_values', nxt['rule_choices'])
        self.assertNotIn('share_mlp', nxt['allowed_changes'])
        self.assertNotIn(1, nxt['allowed_changes']['repeats'])
        self.assertEqual(nxt['sharing']['parameters'], 11272336)

    def test_all_aliases_and_gradients(self):
        device = training_device('smoke')
        signatures = set()
        for settings in configurations():
            c = baseline('smoke') | settings
            model = build_model(c, 'smoke', device)
            ids = sources(c)
            layers = model.transformer.h
            self.assertEqual(len(layers),len(ids))
            self.assertEqual(sum(p.numel() for p in model.parameters()),
                             parameter_count(c, PROFILES['smoke']['width']))
            def aliases(mods):
                return tuple(next(i for i,m in enumerate(mods) if m is obj) for obj in mods)
            a = aliases([b.attn for b in layers])
            m = aliases([b.mlp for b in layers])
            v = aliases([model.value_embeds[str(i)] for i in range(1,len(ids),2)])
            for key, actual, slots in zip(TIES,(a,m,v),(ids,ids,ids[1::2])):
                expected = tuple(slots.index(s) for s in slots) if c[key] else tuple(range(len(slots)))
                self.assertEqual(actual, expected)
            signatures.add((a,m,v))
            if c['unique_layers']==4 and c['repeats']==2:
                opt = optimizer_for(model, c)
                trainable = [id(p) for g in opt.param_groups for p in g['params']]
                self.assertCountEqual(trainable,[id(p) for p in model.parameters()])
                x=torch.arange(8).unsqueeze(0)
                loss=model(x,x)
                loss.backward()
                self.assertTrue(all(p.grad is not None and torch.isfinite(p.grad).all()
                                    for p in model.parameters()))
        self.assertEqual(len(signatures),160)

    def test_team_matched_parameter_pairs(self):
        config=baseline('team', 'depth_plus')
        self.assertEqual(sources(config), (0,1,2,3,0,1,2,3))
        self.assertEqual(sources(config | {'layout':'pairs'}), (0,1,0,1,2,3,2,3))
        for field in ('share_mlp','share_values'):
            c=config | {field:False}
            model=build_model(c,'team',training_device('smoke'))
            self.assertEqual(sum(p.numel() for p in model.parameters()),11272336)

    def test_partial_tying_survives_export_reload(self):
        data,_ = corpus('smoke')
        device=training_device('smoke')
        with TemporaryDirectory() as folder:
            for change in [{'share_values':False}, {'share_attention':False},
                           {'share_mlp':False,'share_attention':False}]:
                c=baseline('smoke','depth_plus') | {'layout':'pairs'} | change
                f=Path(folder)/'model.ptz'
                result=train(c,'smoke',data,42,f)
                self.assertEqual(result['status'],'ok')
                self.assertEqual(result['parameters'],parameter_count(c,64))
                self.assertEqual(result['val_bpb'],evaluate(f,result['model_sha256'],data,'dev',device))
