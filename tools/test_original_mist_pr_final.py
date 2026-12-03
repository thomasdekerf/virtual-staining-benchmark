"""Portable adapter boundary tests; private qualification evidence stays local."""
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import original_mist_pr_final as adapter


def rows():
    return [dict(id='strict-'+split,split=split,n=n,rankable=True,partial=False,metrics={'lpips':.4}) for split,n in [('val',704),('test',700)]]


class OriginalMISTPRAdapterTests(unittest.TestCase):
    def test_exact_loader_pins_qualifier_and_independent_review_before_execution(self):
        with TemporaryDirectory() as directory:
            workspace=Path(directory);package=workspace/adapter.PACKAGE;package.mkdir(parents=True)
            qualifier=package/'qualify_mist_pr.py';qualifier.write_text('MARKER="exact-reviewed-module"\n')
            review=workspace/'review.json';review.write_text(json.dumps(dict(passed=True,public_run_id=adapter.RID,source_sha256=adapter.SOURCE)))
            digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
            with patch.object(adapter,'QUALIFIER_SHA',digest(qualifier)),patch.object(adapter,'REVIEW_SHA',digest(review)):
                module,bound=adapter.load_reviewed(workspace,review)
                self.assertEqual(module.MARKER,'exact-reviewed-module');self.assertTrue(bound['passed'])
                qualifier.write_text('raise RuntimeError("must not execute changed code")\n')
                with self.assertRaisesRegex(ValueError,'Exact independently reviewed'):
                    adapter.load_reviewed(workspace,review)

    def test_foreign_or_unapproved_review_cannot_admit_even_with_matching_file_digest(self):
        for field,value in [('passed',False),('public_run_id','foreign'),('source_sha256','0'*64)]:
            with self.subTest(field=field),TemporaryDirectory() as directory:
                workspace=Path(directory);package=workspace/adapter.PACKAGE;package.mkdir(parents=True)
                qualifier=package/'qualify_mist_pr.py';qualifier.write_text('MARKER=True\n')
                review=workspace/'review.json';data=dict(passed=True,public_run_id=adapter.RID,source_sha256=adapter.SOURCE);data[field]=value
                review.write_text(json.dumps(data));digest=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
                with patch.object(adapter,'QUALIFIER_SHA',digest(qualifier)),patch.object(adapter,'REVIEW_SHA',digest(review)):
                    with self.assertRaisesRegex(ValueError,'Only the original source1667'):
                        adapter.load_reviewed(workspace,review)

    def test_changed_review_bytes_or_symlink_are_rejected(self):
        with TemporaryDirectory() as directory:
            workspace=Path(directory);package=workspace/adapter.PACKAGE;package.mkdir(parents=True)
            qualifier=package/'qualify_mist_pr.py';qualifier.write_text('MARKER=True\n')
            review=workspace/'review.json';review.write_text('{}');alias=workspace/'alias.json';alias.symlink_to(review)
            with patch.object(adapter,'QUALIFIER_SHA',hashlib.sha256(qualifier.read_bytes()).hexdigest()),patch.object(adapter,'REVIEW_SHA',hashlib.sha256(review.read_bytes()).hexdigest()):
                with self.assertRaises(ValueError):adapter.load_reviewed(workspace,alias)
                review.write_text('{"changed":true}')
                with self.assertRaises(ValueError):adapter.load_reviewed(workspace,review)

    def test_adapter_delegates_both_record_and_policy_through_the_same_verified_binding(self):
        seen=[];review={'passed':True};run={'id':adapter.RID};policy={'eligible_run_ids':[adapter.RID]}
        module=SimpleNamespace(import_run=lambda r,v,w:seen.append(('run',r,v,w))or{'qualified':True},
            admit_policy=lambda p,v,w:seen.append(('policy',p,v,w))or{'admitted':True})
        with patch.object(adapter,'load_reviewed',return_value=(module,review)),patch.object(adapter,'gate_projection',return_value={'actual_gate':True}):
            result,admitted=adapter.integrate(run,policy,'workspace','review')
            self.assertIn('final evaluation excluded',result.pop('time_definition'))
            self.assertEqual((result,admitted),({'qualified':True,'native_gate_evidence':{'actual_gate':True}},{'admitted':True}))
        self.assertEqual(seen,[('run',run,review,'workspace'),('policy',policy,review,'workspace')])

    def test_first_refresh_unranked_and_unrelated_runs_pass_through_without_qualification(self):
        for runs in [{'other':{'evaluations':rows()}},{adapter.RID:{'evaluations':[dict(id='monitor',rankable=False)]}}]:
            with patch.object(adapter,'load_reviewed',side_effect=AssertionError('No previous scored original record')):
                self.assertIs(adapter.status_view(runs,'workspace','review'),runs)

    def test_repeat_status_view_requalifies_exact_two_scientific_objects_without_mutating_input(self):
        run={'id':adapter.RID,'evaluations':[dict(id='monitor',rankable=False)]+rows(),'curves':{'loss':[[1,.2]]},'gallery':[{'image':'unchanged'}]}
        runs={adapter.RID:run,'unrelated':{'evaluations':rows()}};before=copy.deepcopy(runs);seen=[]
        module=SimpleNamespace(import_run=lambda r,v,w:seen.append(copy.deepcopy(r))or copy.deepcopy(run))
        with patch.object(adapter,'load_reviewed',return_value=(module,{'passed':True})):
            out=adapter.status_view(runs,'workspace','review')
        self.assertEqual(seen,[run]);self.assertEqual(runs,before)
        self.assertEqual(out[adapter.RID]['evaluations'],[dict(id='monitor',rankable=False)])
        self.assertEqual(out[adapter.RID]['curves'],run['curves']);self.assertEqual(out[adapter.RID]['gallery'],run['gallery'])
        self.assertIs(out['unrelated'],runs['unrelated'])

    def test_foreign_extra_partial_duplicate_or_changed_previously_scored_rows_cannot_enter_status_view(self):
        mutations=[lambda r:r['evaluations'].append(dict(id='foreign',split='test',n=700,rankable=True,partial=False)),
            lambda r:r['evaluations'].append(copy.deepcopy(r['evaluations'][0])),
            lambda r:r['evaluations'][0].update(n=1),lambda r:r['evaluations'][0].update(partial=True),
            lambda r:r['evaluations'][0].update(rankable=1),lambda r:r['evaluations'][0].update(n=704.0),
            lambda r:r['evaluations'][0]['metrics'].update(lpips=.001)]
        for index,mutate in enumerate(mutations):
            with self.subTest(index=index):
                valid={'id':adapter.RID,'evaluations':rows()};run=copy.deepcopy(valid);mutate(run)
                module=SimpleNamespace(import_run=lambda *args:copy.deepcopy(valid))
                with patch.object(adapter,'load_reviewed',return_value=(module,{'passed':True})):
                    with self.assertRaises(ValueError):adapter.status_view({adapter.RID:run},'workspace','review')

    def test_raw_qualification_failure_propagates_before_creating_any_status_view(self):
        run={'id':adapter.RID,'evaluations':rows()};before=copy.deepcopy(run)
        def reject(*args):raise ValueError('raw qualification failed')
        with patch.object(adapter,'load_reviewed',return_value=(SimpleNamespace(import_run=reject),{'passed':True})):
            with self.assertRaisesRegex(ValueError,'raw qualification failed'):
                adapter.status_view({adapter.RID:run},'workspace','review')
        self.assertEqual(run,before)

    def test_gate_projection_uses_bound_raw_values_and_rejects_changed_capture_or_false_update(self):
        with TemporaryDirectory() as directory:
            workspace=Path(directory);capture=workspace/'capture.json'
            gate=dict(source_sha256=adapter.SOURCE,world_size=4,passed=True,resume=True,full_width=True,
                actual_model_tensor_update=True,positive_learning_rate=True,first_leg_model_tensor_sha256='1'*64,resumed_model_tensor_sha256='2'*64)
            def bind(value):
                text=json.dumps(value);digest=hashlib.sha256(text.encode()).hexdigest()
                capture.write_text(json.dumps({'files':{'gate/smoke_receipt.json':dict(text=text,sha256=digest)}}))
                profile={'actual_raw_capture':{'path':'capture.json','sha256':hashlib.sha256(capture.read_bytes()).hexdigest()},'files':{'gate/smoke_receipt.json':{'sha256':digest}}}
                return SimpleNamespace(profile=lambda:profile)
            module=bind(gate);projection=adapter.gate_projection(module,workspace)
            self.assertEqual(projection['world_size'],4);self.assertIs(projection['actual_tensor_update'],True)
            capture.write_text('{}')
            with self.assertRaises(ValueError):adapter.gate_projection(module,workspace)
            for key,value in [('actual_model_tensor_update',False),('world_size',1),('positive_learning_rate',False),('source_sha256','foreign'),('resumed_model_tensor_sha256','1'*64)]:
                changed=dict(gate);changed[key]=value
                with self.subTest(key=key),self.assertRaises(ValueError):adapter.gate_projection(bind(changed),workspace)


if __name__=='__main__':unittest.main()
