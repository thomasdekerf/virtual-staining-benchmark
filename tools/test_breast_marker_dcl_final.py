"""Portable authorization, repeat-refresh and whole-object preservation controls."""
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import breast_marker_dcl_final as m


class DCLPublication(unittest.TestCase):
    def fixture(self,root):
        value=dict(schema='reviewed_DCL_MIST_ER_publication_input_v1',public_scores_authorized=True,
            run_id=m.RID,source_sha256=m.SOURCE,scientific_config_sha256=m.SCIENTIFIC_CONFIG,
            checkpoint_sha256=m.SELECTED,qualifier_sha256=m.QUALIFIER_SHA,independent_review_sha256='a'*64,
            evaluations=[dict(id=split,dataset='MIST',marker='ER',split=split,n=n,metrics={'lpips':.4},checkpoint_sha256=m.SELECTED,training_source_sha256=m.SOURCE,evaluation_source_sha256=m.SOURCE,rankable=True,partial=False,evidence={'preserve':'entire object'})for split,n in [('val',785),('test',1100)]],
            qualified_fields=dict(training_complete=True,evaluation_complete=True,native_adequacy_verified=True,state='Evaluated'),
            sources=[dict(file='reviewed/frozen.json',sha256='b'*64)])
        path=root/'fixture.json';path.write_text(json.dumps(value))
        return path,value

    def run_row(self):
        return dict(id=m.RID,model='dclgan',datasets=['MIST'],marker='ER',task='ihc',source_sha256=m.SOURCE,scientific_config_sha256=m.SCIENTIFIC_CONFIG,evaluations=[],curves=[{'old':'curve'}],gallery=[{'old':'image'}],sources=[{'old':'source'}])

    def sealed(self,path):
        return patch.multiple(m,INPUT=path,INPUT_SHA=hashlib.sha256(path.read_bytes()).hexdigest(),REVIEW_SHA='a'*64)

    def test_unsealed_changed_or_symlink_input_cannot_authorize_scores(self):
        with TemporaryDirectory()as d:
            root=Path(d);path,value=self.fixture(root)
            with patch.object(m,'INPUT_SHA',None),self.assertRaises(ValueError):m.load_input()
            with self.sealed(path):
                path.write_text('{}')
                with self.assertRaises(ValueError):m.load_input()
            path,value=self.fixture(root);alias=root/'alias.json';alias.symlink_to(path)
            with self.sealed(alias),self.assertRaises(ValueError):m.load_input()

    def test_only_exact_authorized_full_marker_splits_are_admitted(self):
        for mutate in [lambda v:v.update(public_scores_authorized=False),lambda v:v.update(run_id='foreign'),lambda v:v.update(independent_review_sha256='c'*64),lambda v:v['evaluations'][0].update(n=10),lambda v:v['evaluations'][1].update(marker='PR'),lambda v:v['evaluations'][0].update(rankable=False),lambda v:v['evaluations'].append(copy.deepcopy(v['evaluations'][0]))]:
            with self.subTest(mutate=mutate),TemporaryDirectory()as d:
                root=Path(d);path,value=self.fixture(root);mutate(value);path.write_text(json.dumps(value))
                with self.sealed(path),self.assertRaises(ValueError):m.load_input()

    def test_portable_repeat_import_preserves_all_existing_payloads(self):
        with TemporaryDirectory()as d:
            root=Path(d);path,value=self.fixture(root);run=self.run_row();original=copy.deepcopy(run)
            with self.sealed(path):
                out=m.integrate_run(run,root)
                self.assertEqual(run,original);self.assertEqual(out['curves'],run['curves']);self.assertEqual(out['gallery'],run['gallery'])
                self.assertEqual(m.integrate_run(out,root),out)
                foreign=dict(id='old',evaluations=[{'id':'prior','metrics':{'ssim':.6}}],gallery=[{'old':1}])
                self.assertIs(m.integrate_run(foreign,root),foreign)
                data={'runs':[copy.deepcopy(foreign),copy.deepcopy(run)]};before=copy.deepcopy(data)
                result=m.integrate(data,root);self.assertEqual(result['scientific_evaluations_added'],2);self.assertEqual(data['runs'][0],before['runs'][0])
                self.assertEqual(m.integrate(data,root)['scientific_evaluations_added'],0)
                self.assertEqual(data['runs'][1]['evaluations'],value['evaluations'])

    def test_foreign_recipe_or_changed_published_whole_object_fails(self):
        for mutate in [lambda r:r.update(marker='PR'),lambda r:r.update(model='pix2pix'),lambda r:r.update(source_sha256='c'*64),lambda r:r.update(scientific_config_sha256='c'*64),lambda r:r.update(evaluations=[{'id':'foreign'}])]:
            with self.subTest(mutate=mutate),TemporaryDirectory()as d:
                root=Path(d);path,value=self.fixture(root);run=self.run_row();mutate(run)
                with self.sealed(path),self.assertRaises(ValueError):m.integrate_run(run,root)

    def test_status_view_is_a_copy_and_scientific_evidence_must_match(self):
        with TemporaryDirectory()as d:
            root=Path(d);path,value=self.fixture(root);run=self.run_row();run['evaluations']=copy.deepcopy(value['evaluations']);known={m.RID:run,'old':{'id':'old','evaluations':[{'id':'unchanged'}]}};before=copy.deepcopy(known)
            with self.sealed(path):
                view=m.status_view(known,root);self.assertEqual(known,before);self.assertEqual(view[m.RID]['evaluations'],[]);self.assertEqual(view['old'],known['old'])
                known[m.RID]['evaluations'][0]['evidence']['preserve']='changed'
                with self.assertRaises(ValueError):m.status_view(known,root)

    def test_explicit_missing_or_changed_private_review_is_not_ignored(self):
        with TemporaryDirectory()as d:
            root=Path(d);path,value=self.fixture(root)
            with self.sealed(path):
                with self.assertRaises(ValueError):m.reviewed_input(root,root/'missing.json')
                review=root/m.DEFAULT_REVIEW;review.parent.mkdir(parents=True);review.write_text('{}')
                with self.assertRaises(ValueError):m.reviewed_input(root)

    def test_policy_changes_only_the_existing_DCL_owner(self):
        with TemporaryDirectory()as d:
            root=Path(d);path,value=self.fixture(root);policy=dict(eligible_run_ids=[m.RID,'old'],status_only_run_ids=[m.RID,'old'],excluded_runs={'foreign':'held'},breast_marker_qualified_run_ids=['qualified_old']);original=copy.deepcopy(policy)
            with self.sealed(path):
                out=m.admit_policy(policy,root);self.assertEqual(policy,original);self.assertEqual(out['status_only_run_ids'],['old']);self.assertEqual(out['excluded_runs'],original['excluded_runs']);self.assertEqual(set(out['breast_marker_qualified_run_ids']),{m.RID,'qualified_old'})
                policy['eligible_run_ids']=['old']
                with self.assertRaises(ValueError):m.admit_policy(policy,root)


if __name__=='__main__':unittest.main()
