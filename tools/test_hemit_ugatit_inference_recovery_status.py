"""Actual metadata bindings and negative controls for one queued operational lineage."""
from pathlib import Path
import copy
import json
import sys
import unittest
from unittest.mock import patch
import hemit_ugatit_inference_recovery_status as m
WORKSPACE=Path(__file__).resolve().parents[2]

class CurrentUGAT(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  if not (WORKSPACE/m.PACKAGE).exists():raise unittest.SkipTest('External HPC metadata is not shipped with standalone site CI')
  before=set(sys.modules);cls.binding=m.reviewed_recovery(WORKSPACE)
  cls.snapshot=m.read(WORKSPACE/'artifacts/new_datasets_20261125/progress/20261203T085203Z.json')
  assert not any(n=='torch'or n.startswith(('torch.','virtual_staining'))for n in set(sys.modules)-before)

 def parts(self,count=34):
  old=dict(id=m.OLD_RID,model='u_gat_it',source_sha256=m.OLD_SOURCE,normalization={'method':'uint8/255'},last_step=0,
    failure_diagnosis={'error':"KeyError: 'model'"},evaluations=[{'id':'whole-prior-object-must-survive'}],curves={'legacy':[[1,.5]]})
  runs={m.OLD_RID:old};rows=[dict(model='u_gat_it',run_id=m.OLD_RID,status='failed')]
  rows += [dict(model='other'+str(i),run_id='other'+str(i),status='evaluated')for i in range(count-1)]
  data=dict(hemit_campaign=dict(model_families=count,rows=rows),gpu_activity=dict(jobs=[dict(job='unrelated',status='RUNNING',dataset='BCI',gpus=4)]))
  def register(r):runs[r['id']]=r
  def fresh(rid,model,dataset):return dict(id=rid,model=model,dataset=dataset)
  def source(p,label):return dict(file=str(Path(p).relative_to(WORKSPACE)),sha256=m.sha(p),label=label)
  return data,runs,register,fresh,source

 def policy(self):return dict(models={'u_gat_it':{}},eligible_run_ids=[m.OLD_RID],status_only_run_ids=[m.OLD_RID])

 def test_actual_review_release_source_and_full_native_recipe(self):
  b=self.binding;self.assertEqual(b['task']['public_run_id'],m.RID);self.assertEqual(b['release']['task_job_ids'],[m.JOB])
  self.assertEqual(b['minimum']['horizon'],1000000);self.assertEqual(b['minimum']['patience'],8)
  self.assertEqual(m.observed_queue(self.snapshot,b)['state'],'PENDING')
  self.assertTrue(b['release']['storage_admission']['passed'])

 def test_foreign_source_or_gate_capacity_review_cannot_admit_release(self):
  plan=m.read(WORKSPACE/m.PACKAGE/'prepared_final/campaign.json');review=m.read(WORKSPACE/m.PACKAGE/'independent_source_review.json')
  release=copy.deepcopy(self.binding['release'])
  for key,value in [('source_sha256','0'*64),('task_job_ids',['foreign_0']),('fresh_from_scratch',False)]:
   bad=copy.deepcopy(release);bad[key]=value
   with self.assertRaises(ValueError):m.verify_receipt_chain(plan,review,bad)

 def test_queue_absence_or_held_job_does_not_infer_completion(self):
  for kind in ['absent','held','wrong_gpu','foreign_owner_snapshot_time']:
   s=copy.deepcopy(self.snapshot)
   if kind=='absent':s['queue']['stdout']='\n'.join(l for l in s['queue']['stdout'].splitlines()if not l.startswith(m.JOB+'|'))
   elif kind=='held':s['queue']['stdout']=s['queue']['stdout'].replace(m.JOB+'|hemit-UGAT-inference-repair|PENDING|',m.JOB+'|hemit-UGAT-inference-repair|PENDING|').replace('(Priority)','(JobHeldUser)')
   elif kind=='wrong_gpu':s['queue']['stdout']='\n'.join(l.replace('gres/gpu:4','gres/gpu:2')if l.startswith(m.JOB+'|')else l for l in s['queue']['stdout'].splitlines())
   else:s['captured_utc']='2026-12-01T00:00:00+00:00'
   with self.assertRaises(ValueError):m.observed_queue(s,self.binding)

 def test_repeat_initial_status_preserves_prior_entire_object_and_GPU_inventory(self):
  for count in [34,36]:
   parts=self.parts(count);old=copy.deepcopy(parts[1][m.OLD_RID]);policy=self.policy()
   for _ in range(2):result=m.integrate(WORKSPACE,*parts,policy=policy)
   run=result['run'];self.assertEqual(parts[1][m.OLD_RID],old);self.assertEqual(run['state'],'Queued')
   self.assertEqual(run['last_step'],0);self.assertFalse(run['gate_passed']);self.assertFalse(run['training_complete'])
   self.assertEqual(run['curves'],{});self.assertEqual(run['evaluations'],[]);self.assertEqual(run['gallery'],[])
   self.assertEqual(parts[0]['hemit_campaign']['model_families'],count);self.assertEqual(parts[0]['gpu_activity']['own_training_gpus'],4)
   self.assertEqual(len([v for v in parts[0]['gpu_activity']['jobs']if v['job']==m.JOB]),1)
   self.assertEqual(run['operational_replacement_for'],m.OLD_RID);self.assertEqual(run['logical_models_added'],0)
   self.assertNotIn('/sofia/',run['configuration']);self.assertIn('best4000 and last10001',run['notes'])

 def test_existing_new_scientific_evidence_cannot_be_cleared(self):
  for key,value in [('gate_passed',True),('last_step',4),('evaluations',[{'id':'protected'}]),('curves',{'train/loss':[[1,.4]]})]:
   parts=self.parts();parts[1][m.RID]=dict(source_sha256=m.SOURCE,config_sha256=m.CONFIG,**{key:value})
   before=copy.deepcopy(parts[:2])
   with self.assertRaises(ValueError):m.integrate(WORKSPACE,*parts,policy=self.policy())
   self.assertEqual(parts[:2],before)

 def test_real_production_evidence_forces_separate_reviewed_progress_import(self):
  actual=m.read;observation_path=WORKSPACE/m.OBSERVATION_PATH
  for name in ['runs/u_gat_it/status.json','runs/u_gat_it/history.jsonl']:
   def changed(path):
    value=actual(path)
    if Path(path)==observation_path:value['metadata'][name]['exists']=True
    return value
   with patch.object(m,'read',side_effect=changed):
    with self.assertRaisesRegex(ValueError,'Actual production metadata is now available'):
     m.integrate(WORKSPACE,*self.parts(),policy=self.policy())

 def test_source_inventory_and_runtime_binding_tampering_is_rejected(self):
  actual=m.read;observation_path=WORKSPACE/m.OBSERVATION_PATH
  for kind in ['source','inventory','release']:
   def changed(path):
    value=actual(path)
    if Path(path)==observation_path:
     if kind=='source':value['actual_source_sha256']=m.OLD_SOURCE
     elif kind=='inventory':value['source_files_verified'].pop(next(iter(value['source_files_verified'])))
     else:value['metadata']['campaign.json']['sha256']='0'*64
    return value
   with patch.object(m,'read',side_effect=changed):
    with self.assertRaises(ValueError):m.integrate(WORKSPACE,*self.parts(),policy=self.policy())

if __name__=='__main__':unittest.main()
