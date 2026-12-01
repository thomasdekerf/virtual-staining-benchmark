"""Ten operational replacements admit execution evidence without parent scores."""
import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import yaml
import pixrestore_recovery_status as adapter
import test_recent_breast_status as old_tests
from breast_campaign_results import queue_rows
from native_breast_status import native_digest
from refresh_breast_campaigns import verify_preserved


def fixture(base):
    original=base/'original';original.mkdir()
    plan_path,_,_=old_tests.fixture(original)
    oldplan=adapter.read(plan_path)
    previous={t['public_run_id']:dict(task=t,config=original/'configs'/Path(t['config']).name)
              for t in oldplan['tasks']if t['model']=='pixrestore'}
    for bound in previous.values():
        task=bound['task'];task['target_minimum_updates']=250000
        cfg=yaml.safe_load(bound['config'].read_text());cfg['output_dir']=task['run_dir'];cfg['study']='original_'+task['id']
        bound['config'].write_text(yaml.safe_dump(cfg))
    root=base/'recovery';root.mkdir();(root/'configs').mkdir()
    tasks=[];resources=[];jobs=[]
    for i,(rid,bound) in enumerate(previous.items()):
        prior=bound['task'];cfg=yaml.safe_load(bound['config'].read_text());task=copy.deepcopy(prior)
        cfg['output_dir']=adapter.ROOT+'/runs/'+task['id'];cfg['study']='pixrestore_frozen_router_proof_recovery_'+task['id']
        cfg['paired_protocol']['canonical_source_fingerprint']=adapter.SOURCE
        cfg['paired_protocol']['native_fixed_router_accounting']='exact_author_zero_frozen_layer_gates_pair_v1'
        cfg['native_continuation']['operational_replacement_for']=rid
        config=root/'configs'/Path(task['config']).name;config.write_text(yaml.safe_dump(cfg))
        task.update(index=i,source_sha256=adapter.SOURCE,config=adapter.ROOT+'/configs/'+config.name,
            config_sha256=adapter.sha(config),scientific_config_sha256=native_digest(cfg),
            run_dir=cfg['output_dir'],code_dir=adapter.ROOT+'/code',smoke_run=adapter.ROOT+'/technical_gates/'+task['id'],
            public_run_id='pixrestore_router_recovery__'+task['id']+'_20261130',
            operational_replacement_for=rid,logical_models_added=0,native_continuation=cfg['native_continuation'])
        tasks.append(task);job=f'900100_{i}';jobs.append(job)
        resources.append(dict(job=job,task=task['id'],fields=dict(NumCPUs='96',**{'CPUs/Task':'96'},MinMemoryCPU='7712M',Command=adapter.ROOT+'/train.slurm',WorkDir=adapter.ROOT,ArrayTaskId=str(i),Requeue='1',NumTasks='1',NumNodes='1-1',TimeLimit='04:00:00',ReqTRES='cpu=96,mem=723G,node=1,gres/gpu=4')))
    plan=root/'campaign.json';review=root/'review.json';release=root/'release.json'
    old_tests.write(plan,dict(tasks=tasks,source_sha256=adapter.SOURCE,remote_root=adapter.ROOT,world_size=4,
        logical_models_added=0,operational_replacements=10,test_used_for_selection=False,original_parent_files_preserved=True))
    old_tests.write(review,dict(passed=True,source_sha256=adapter.SOURCE,campaign_sha256=adapter.sha(plan)))
    old_tests.write(release,dict(source_sha256=adapter.SOURCE,campaign_sha256=adapter.sha(plan),released_utc='2026-12-01T09:30:00Z',requested_H200_GPUs=40,
        task_job_ids=jobs,actual_held_resource_review=resources,storage_admission=dict(passed=True),parent_quiescence=dict(old_failed_producers_absent=True)))
    return plan,review,release,previous


def bind(plan,review,previous):
    from contextlib import ExitStack
    stack=ExitStack()
    stack.enter_context(patch.multiple(adapter,CAMPAIGN=adapter.sha(plan),REVIEW=adapter.sha(review)))
    stack.enter_context(patch.object(adapter,'original_reviewed',return_value=previous))
    return stack


class RecoveryControls(unittest.TestCase):
    def test_actual_ten_released_lineages_when_immutable_receipt_available(self):
        workspace=Path(__file__).resolve().parents[2];root=workspace/'artifacts/breast_pixrestore_recovery_20261130'
        release=root/'deployment/release_receipt.json'
        if not release.exists():self.skipTest('Actual release evidence is local, not a CI fixture')
        rows=adapter.reviewed(root/'prepared/campaign.json',root/'independent_source_review.json',release,workspace)
        self.assertEqual(len(rows),10)
        self.assertEqual({r['job']for r in rows.values()},{f'1692734_{i}'for i in range(10)})
        self.assertEqual(len({r['task']['operational_replacement_for']for r in rows.values()}),10)

    def test_ten_distinct_replacements_preserve_both_original_parent_links(self):
        with tempfile.TemporaryDirectory()as tmp:
            plan,review,release,old=fixture(Path(tmp))
            with bind(plan,review,old):rows=adapter.reviewed(plan,review,release,Path(tmp))
            self.assertEqual(len(rows),10)
            self.assertTrue(all(rid!=v['task']['operational_replacement_for']for rid,v in rows.items()))
            self.assertEqual({v['task']['parent_public_run_id']for v in rows.values()},
                             {v['task']['parent_public_run_id']for v in old.values()})
            self.assertTrue(all(v['task']['target_minimum_updates']==250000 for v in rows.values()))

    def test_changed_source_jobs_resources_and_admission_reject(self):
        for field in ('source','jobs','count','cpu','gpu','memory','nodes','tasks','wall','requeue','storage','quiescence','unreleased'):
            with self.subTest(field=field),tempfile.TemporaryDirectory()as tmp:
                plan,review,release,old=fixture(Path(tmp));value=adapter.read(release)
                if field=='source':value['source_sha256']='0'*64
                elif field=='jobs':value['task_job_ids'][0]=value['task_job_ids'][1]
                elif field=='count':value['task_job_ids'].pop()
                elif field=='storage':value['storage_admission']['passed']=False
                elif field=='quiescence':value['parent_quiescence']['old_failed_producers_absent']=False
                elif field=='unreleased':value.pop('released_utc')
                else:
                    key,val={'cpu':('NumCPUs','24'),'gpu':('ReqTRES','cpu=96,node=1,gres/gpu=1'),'memory':('MinMemoryCPU','1M'),
                        'nodes':('NumNodes','2'),'tasks':('NumTasks','2'),'wall':('TimeLimit','00:10:00'),'requeue':('Requeue','0')}[field]
                    value['actual_held_resource_review'][0]['fields'][key]=val
                old_tests.write(release,value)
                with bind(plan,review,old),self.assertRaises(ValueError):adapter.reviewed(plan,review,release,Path(tmp))

    def test_resealed_scientific_or_parent_change_reject(self):
        for change in ('loss','horizon','adam','parent','predecessor'):
            with self.subTest(change=change),tempfile.TemporaryDirectory()as tmp:
                plan,review,release,old=fixture(Path(tmp));value=adapter.read(plan);t=value['tasks'][0];cp=plan.parent/'configs'/Path(t['config']).name;cfg=yaml.safe_load(cp.read_text())
                if change=='loss':cfg['loss']={'new_objective':True}
                elif change=='horizon':cfg['train']['max_steps']=20000
                elif change=='adam':cfg['train']['lr']=.001
                elif change=='parent':t['parent_checkpoint']['sha256']='0'*64
                else:t['operational_replacement_for']='unreviewed-parent'
                cp.write_text(yaml.safe_dump(cfg));t['config_sha256']=adapter.sha(cp);t['scientific_config_sha256']=native_digest(cfg);old_tests.write(plan,value)
                for p in (review,release):
                    x=adapter.read(p);x['campaign_sha256']=adapter.sha(plan);old_tests.write(p,x)
                with bind(plan,review,old),self.assertRaises((ValueError,KeyError)):adapter.reviewed(plan,review,release,Path(tmp))

    def test_execution_only_never_copies_old_scores_or_changes_old_failures(self):
        with tempfile.TemporaryDirectory()as tmp:
            plan,review,release,old=fixture(Path(tmp))
            with bind(plan,review,old):rows=adapter.reviewed(plan,review,release,Path(tmp))
            parents={}
            for value in rows.values():
                t=value['task']
                for rid in (t['parent_public_run_id'],t['operational_replacement_for']):
                    parents[rid]=dict(id=rid,state='Failed / needs attention',failed_run=True,evaluations=[dict(id=rid+'-score',rankable=True,metrics=dict(ssim=.9))],gallery=[dict(pred='unchanged.png')])
            original=copy.deepcopy(parents);snapshot=dict(captured_utc='2026-12-01T09:30:00Z',targets=[],queue=dict(returncode=0,stdout=''),accounting=dict(returncode=0,stdout=''))
            for rid,value in rows.items():
                t=value['task'];snapshot['targets'].append(dict(run_dir=t['run_dir'],job_id=value['job'],model='pixrestore',dataset=t['dataset'],marker=t['marker'],metadata={'config.yml':dict(exists=True,sha256=adapter.sha(value['config']),text=value['config'].read_text()),'final_evaluation.json':dict(data=dict(fake_score=999,rankable=True))}))
                snapshot['queue']['stdout']+=value['job']+'|recovery|PENDING|0:00|Priority|gres/gpu:4|\n'
            result=adapter.integrate(dict(models=[dict(id='pixrestore',name='PixRestore')]),parents,snapshot,queue_rows(snapshot),rows)
            self.assertEqual(parents,original)
            self.assertTrue(all(r['evaluations']==[] and r['logical_models_added']==0 and not r['evaluation_complete'] for r in result))
            self.assertTrue(all(r['parent_run_id']!=r['operational_replacement_for']for r in result))
            proof={(r['id'],e['id']):e for r in parents.values()for e in r['evaluations']}
            self.assertEqual(verify_preserved(proof,dict(runs=[*parents.values(),*result])),len(proof))
            policy=adapter.admit(dict(eligible_run_ids=list(parents),status_only_run_ids=[]),rows,review,release)
            self.assertEqual(set(policy['status_only_run_ids']),set(rows))
            poisoned=copy.deepcopy(result[0]);poisoned['evaluations']=[dict(rankable=True)]
            with self.assertRaises(ValueError):adapter.integrate(dict(models=[dict(id='pixrestore',name='PixRestore')]),{poisoned['id']:poisoned},snapshot,queue_rows(snapshot),rows)

if __name__=='__main__':unittest.main()
