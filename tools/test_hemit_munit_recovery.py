"""Temporary metadata fixtures for one unscored numerical recovery lineage."""
import copy
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

from hemit_expansion_final import MUNIT_REPAIR_SOURCE, declared_supersessions, load_profile
from hemit_expansion_results import correct_archived_munit_diagnosis


class MUNITRecoveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.old=dict(source_sha256='d6a41bd8c37ed5cf49905f9f888b052851991170fee3c36ff3639b0971d09653',tasks=[dict(model='munit')])
        self.new=dict(source_sha256=MUNIT_REPAIR_SOURCE,fresh_seed42_no_checkpoint_initialization=True,
            tasks=[dict(model='munit',initialization_kind='fresh_seed42',resume_from_existing_checkpoint=False)])
        self.failure=dict(passed=True,inspection_job='1688546',checkpoints=[
            dict(label=label,checkpoint=dict(sha256=digest),checkpoint_unchanged=True,
                native_meta_mapping_unambiguous=True,total_positive_Infinity_second_moment_elements=1,
                all_system_parameters_and_buffers_finite_and_expected_shape_dtype=True)
            for label,digest in [('best2000','7d1cab8bb45a78b0fb5e05b2f68e5b0ac8bab7863c08f0ec83d020b907174b00'),
                                 ('last13000','98f4e4b04d1103b3aa1fa6cf95e0922f0f25d426d80871fe1237fa3a4b49c728')]])

    def bind(self,name,value):
        path=self.root/name;path.write_text(json.dumps(value))
        return dict(path=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest())

    def check(self,evaluations=()):
        old=self.bind('old.json',self.old);new=self.bind('new.json',self.new);failure=self.bind('failure.json',self.failure)
        registry=dict(campaigns=[
            dict(remote_root='/old',campaign=old['path'],campaign_sha256=old['sha256'],
                superseded_models=dict(munit=dict(replacement_remote_root='/new',failure_receipt=failure))),
            dict(remote_root='/new',campaign=new['path'],campaign_sha256=new['sha256'])])
        return declared_supersessions(self.root,registry,{'hemit_dataset__munit_seed42':dict(evaluations=list(evaluations))})

    def test_exact_unscored_fresh_recovery_and_idempotent_new_source_score(self):
        self.assertEqual(self.check(),{'/old':{'munit'},'/new':set()})
        self.check([dict(rankable=True,source_sha256=MUNIT_REPAIR_SOURCE)])

    def test_original_scored_trial_cannot_be_superseded(self):
        with self.assertRaises(ValueError):self.check([dict(rankable=True,source_sha256=self.old['source_sha256'])])

    def test_unsafe_checkpoint_reuse_or_unknown_source_rejected(self):
        for kind in ['source','fresh','resume','initialization','extra_model']:
            original=copy.deepcopy(self.new)
            if kind=='source':self.new['source_sha256']='0'*64
            if kind=='fresh':self.new['fresh_seed42_no_checkpoint_initialization']=False
            if kind=='resume':self.new['tasks'][0]['resume_from_existing_checkpoint']=True
            if kind=='initialization':self.new['tasks'][0]['initialization_kind']='old_checkpoint'
            if kind=='extra_model':self.new['tasks'].append(dict(model='other'))
            with self.subTest(kind=kind),self.assertRaises(ValueError):self.check()
            self.new=original

    def test_missing_or_different_actual_optimizer_failure_evidence_rejected(self):
        for kind in ['job','hash','changed','mapping','no_inf','missing']:
            original=copy.deepcopy(self.failure)
            if kind=='job':self.failure['inspection_job']='other'
            if kind=='hash':self.failure['checkpoints'][0]['checkpoint']['sha256']='0'*64
            if kind=='changed':self.failure['checkpoints'][0]['checkpoint_unchanged']=False
            if kind=='mapping':self.failure['checkpoints'][0]['native_meta_mapping_unambiguous']=False
            if kind=='no_inf':self.failure['checkpoints'][0]['total_positive_Infinity_second_moment_elements']=0
            if kind=='missing':self.failure['checkpoints'].pop()
            with self.subTest(kind=kind),self.assertRaises(ValueError):self.check()
            self.failure=original

    def old_run(self):
        return dict(source_sha256=self.old['source_sha256'],sources=[],evaluations=[],
            failure_diagnosis=dict(kind='recurrent_nonfinite_generator_gradient',
                safe_resume_checkpoint_step=13000,last_finite_logged_step=13300,
                failure_step_window_inclusive=[13301,13350],numerical_cause_identified=False))

    def diagnosis_state(self):
        analysis=self.bind('inspection.json',self.failure)
        return dict(operational_failures=[dict(model='munit',source_sha256=self.old['source_sha256'],
            optimizer_second_moment_overflow_confirmed=True,safe_resume_checkpoint_step=None,
            checkpoint_inspection_analysis=analysis['path'],checkpoint_inspection_analysis_sha256=analysis['sha256'])])

    def source(self,path,label):
        path=Path(path)
        return dict(file=str(path),sha256=hashlib.sha256(path.read_bytes()).hexdigest(),label=label)

    def test_stale_safe_resume_diagnosis_is_corrected_before_history_is_archived(self):
        run=self.old_run();state=self.diagnosis_state()
        correct_archived_munit_diagnosis(self.root,run,state,self.source)
        archived=copy.deepcopy({key:run[key]for key in ['source_sha256','failure_diagnosis','sources']})
        diagnosis=archived['failure_diagnosis']
        self.assertIsNone(diagnosis['safe_resume_checkpoint_step'])
        self.assertTrue(diagnosis['optimizer_second_moment_overflow_confirmed'])
        self.assertTrue(diagnosis['model_weights_finite'])
        self.assertTrue(diagnosis['both_saved_optimizer_states_unsafe_to_resume'])
        self.assertFalse(diagnosis['first_nonfinite_backward_primitive_identified'])
        self.assertFalse(diagnosis['numerical_cause_identified'])
        self.assertEqual(diagnosis['failure_step_window_inclusive'],[13301,13350])
        self.assertEqual(diagnosis['last_finite_logged_step'],13300)
        binding=state['operational_failures'][0]
        self.assertEqual(len(archived['sources']),1)
        self.assertEqual(archived['sources'][0]['file'],binding['checkpoint_inspection_analysis'])
        self.assertEqual(archived['sources'][0]['sha256'],binding['checkpoint_inspection_analysis_sha256'])
        correct_archived_munit_diagnosis(self.root,run,state,self.source)
        self.assertEqual(run['sources'],archived['sources'])
        self.assertEqual(run['evaluations'],[])

    def test_missing_changed_or_unrelated_inspection_cannot_rewrite_the_old_diagnosis(self):
        cases=['missing_failure','other_source','not_confirmed','still_claims_safe',
               'missing_file','changed_bytes','failed_analysis','wrong_job',
               'missing_checkpoint','nonfinite_weights','no_overflow','wrong_checkpoint','ambiguous_mapping']
        for kind in cases:
            with self.subTest(kind=kind):
                run=self.old_run();state=self.diagnosis_state();entry=state['operational_failures'][0]
                path=Path(entry['checkpoint_inspection_analysis'])
                if kind=='missing_failure':state['operational_failures']=[]
                elif kind=='other_source':entry['source_sha256']='0'*64
                elif kind=='not_confirmed':entry['optimizer_second_moment_overflow_confirmed']=False
                elif kind=='still_claims_safe':entry['safe_resume_checkpoint_step']=13000
                elif kind=='missing_file':path.unlink()
                elif kind=='changed_bytes':path.write_text(path.read_text()+'\n')
                else:
                    analysis=copy.deepcopy(self.failure)
                    if kind=='failed_analysis':analysis['passed']=False
                    elif kind=='wrong_job':analysis['inspection_job']='other'
                    elif kind=='missing_checkpoint':analysis['checkpoints'].pop()
                    elif kind=='nonfinite_weights':analysis['checkpoints'][0]['all_system_parameters_and_buffers_finite_and_expected_shape_dtype']=False
                    elif kind=='no_overflow':analysis['checkpoints'][0]['total_positive_Infinity_second_moment_elements']=0
                    elif kind=='wrong_checkpoint':analysis['checkpoints'][0]['checkpoint']['sha256']='0'*64
                    elif kind=='ambiguous_mapping':analysis['checkpoints'][0]['native_meta_mapping_unambiguous']=False
                    path.write_text(json.dumps(analysis))
                    entry['checkpoint_inspection_analysis_sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
                before=copy.deepcopy(run)
                with self.assertRaises((ValueError,KeyError,FileNotFoundError)):
                    correct_archived_munit_diagnosis(self.root,run,state,self.source)
                self.assertEqual(run,before)

    def test_actual_reviewed_profile_can_load_without_training_imports(self):
        workspace=Path(__file__).resolve().parents[2];base=workspace/'artifacts/hemit_expansion_20261127'
        if not(base/'prepared_munit_fp64/campaign.json').is_file():self.skipTest('Private frozen source packet is absent in standalone website CI')
        binding=lambda p:dict(path=str(p),sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        campaign=base/'prepared_munit_fp64/campaign.json';b=binding(campaign)
        entry=dict(campaign=str(campaign),campaign_sha256=b['sha256'],source_manifest=binding(base/'source_manifest_munit_numerical_fix.json'),
            independent_review=binding(base/'review/independent_source_review_munit_fp64.json'))
        before=set(sys.modules);profile=load_profile(workspace,entry,json.loads(campaign.read_text()))
        self.assertEqual(profile['kind'],'catalog')
        self.assertFalse(any(n=='torch'or n.startswith('virtual_staining')for n in set(sys.modules)-before))


if __name__=='__main__':unittest.main()
