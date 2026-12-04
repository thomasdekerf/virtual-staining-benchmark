"""Portable strict-final boundary and scientific preservation controls."""
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import breast_marker_finals as m


class MarkerFinals(unittest.TestCase):
    def files(self,root,ids=None,review_changes=None):
        path=root/m.PACKAGE/'qualify_implicit6.py';path.parent.mkdir(parents=True)
        path.write_text('def reviewed_results(review,workspace):\n    return '+repr({rid:{}for rid in (m.RUN_IDS if ids is None else ids)})+'\n')
        review=root/'review.json';review.write_text(json.dumps(dict(passed=True,source_sha256=m.SOURCE,**(review_changes or{}))))
        return path,review

    def test_exact_pins_and_complete_six_scope_are_required_before_loading(self):
        with TemporaryDirectory()as directory:
            root=Path(directory);path,review=self.files(root)
            with patch.object(m,'QUALIFIER_SHA',hashlib.sha256(path.read_bytes()).hexdigest()),patch.object(m,'REVIEW_SHA',hashlib.sha256(review.read_bytes()).hexdigest()):
                self.assertEqual(set(m.load_reviewed(root,review)[2]),m.RUN_IDS)
                path.write_text('raise RuntimeError("changed source must never execute")\n')
                with self.assertRaisesRegex(ValueError,'Exact independently reviewed'):m.load_reviewed(root,review)

    def test_changed_review_symlink_unapproved_source_and_wrong_six_cannot_authorize_scores(self):
        for case in ['changed','symlink','unapproved','foreign','missing','extra']:
            with self.subTest(case=case),TemporaryDirectory()as directory:
                root=Path(directory);ids=set(m.RUN_IDS)
                if case=='missing':ids.pop()
                if case=='extra':ids.add('foreign_run')
                path,review=self.files(root,ids);value=json.loads(review.read_text())
                if case=='unapproved':value['passed']=False
                if case=='foreign':value['source_sha256']='foreign'
                review.write_text(json.dumps(value));qsha=hashlib.sha256(path.read_bytes()).hexdigest();rsha=hashlib.sha256(review.read_bytes()).hexdigest()
                if case=='changed':review.write_text('{}')
                if case=='symlink':alias=root/'alias.json';alias.symlink_to(review);review=alias
                with patch.object(m,'QUALIFIER_SHA',qsha),patch.object(m,'REVIEW_SHA',rsha),self.assertRaises(ValueError):m.load_reviewed(root,review)

    def test_whole_old_objects_survive_and_only_strictly_imported_new_rows_are_allowed(self):
        old=[dict(id='old',evaluations=[dict(id='old_test',metrics={'lpips':.4},evidence={'sha256':'a'*64})])]
        new=dict(id='qualified',evaluations=[dict(id='val',n=10,rankable=True,partial=False),dict(id='test',n=11,rankable=True,partial=False)])
        published=copy.deepcopy(old)+[copy.deepcopy(new)]
        self.assertEqual(m.verify_scientific_preservation(old,published,[new]),2)
        self.assertEqual(m.verify_scientific_preservation(published,published,[new]),0)
        for mutate in [lambda p:p[0]['evaluations'][0]['metrics'].update(lpips=.001),
                lambda p:p[0]['evaluations'][0]['evidence'].update(sha256='b'*64),
                lambda p:p[0]['evaluations'].clear(),
                lambda p:p[1]['evaluations'].append(dict(id='foreign',rankable=True)),
                lambda p:p[1]['evaluations'].append(copy.deepcopy(p[1]['evaluations'][0]))]:
            changed=copy.deepcopy(published);mutate(changed)
            with self.assertRaises(ValueError):m.verify_scientific_preservation(old,changed,[new])

    def test_technical_or_unqualified_completion_cannot_be_an_evaluated_campaign_target(self):
        run=dict(id='qualified',scheduler_status='COMPLETED',training_complete=True,evaluation_complete=False,native_adequacy_verified=False)
        summary=dict(rows=[dict(run_id='qualified',status='awaiting_review'),dict(run_id='running',status='training')])
        running=dict(id='running',scheduler_status='RUNNING',training_complete=False)
        with self.assertRaises(ValueError):m.final_campaign_summary(copy.deepcopy(summary),[run,running],{'qualified'})
        run.update(evaluation_complete=True,native_adequacy_verified=True)
        result=m.final_campaign_summary(copy.deepcopy(summary),[run,running],{'qualified'})
        self.assertEqual(result['counts']['evaluated'],1);self.assertEqual(result['full_evaluated_targets'],1);self.assertEqual(result['unfinished_requested_training_gpus'],4)
        self.assertEqual(summary['rows'][0]['status'],'awaiting_review')
        with self.assertRaises(ValueError):m.final_campaign_summary(copy.deepcopy(summary),[run,running],{'missing'})


if __name__=='__main__':unittest.main()
