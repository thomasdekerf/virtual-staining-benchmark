"""Exact SHEAF full-final publication/rejection controls; metadata only."""
import copy,json,tempfile,unittest
from pathlib import Path
import sheaf_breast_finals as f

class Scope(unittest.TestCase):
 def test_only_exact10_can_leave_status_only(self):
  ids=sorted(f.expected_ids());self.assertEqual(len(ids),10)
  policy=dict(eligible_run_ids=ids+['foreign'],status_only_run_ids=ids+['foreign'])
  out=f.admit_qualified(policy,ids[:2]);self.assertEqual(len(out['status_only_run_ids']),9);self.assertEqual(len(policy['status_only_run_ids']),11)
  with self.assertRaises(ValueError):f.admit_qualified(policy,['foreign'])

class Actual(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.w=Path(__file__).resolve().parents[2];cls.manifest_path=cls.w/f.ARTIFACT/'raw/20261201T203754Z/manifest.json'
  if not cls.manifest_path.exists():raise unittest.SkipTest('Private actual raw/source evidence absent from site-only checkout')
  cls.profile=f.load_profiles(cls.w)[f.SOURCE];cls.manifest=f.read(cls.manifest_path)
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.folder=Path(self.tmp.name)
 def fixture(self):
  rid='recent_native_continuation__sheafstain_BCI_HER2_20261130';record=copy.deepcopy(self.manifest['records'][rid]);capture=f.read(f.bound_file(record['capture'],self.w));observed=next(r for r in capture['records']if r['run_id']==rid)
  for name,row in record['files'].items():
   dest=self.folder/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.bound_file(row,self.w).read_bytes());record['files'][name]=dict(local_path=str(dest),sha256=f.sha(dest))
  cp=self.folder/'capture.json';record['capture']=dict(local_path=str(cp));self.fx=record,capture,observed,cp;self.sync();return self.profile['rows'][rid]['task'],record
 def sync(self):
  record,capture,observed,cp=self.fx;cp.write_text(json.dumps(capture));record['capture']['sha256']=f.sha(cp)
 def change(self,name,fn):
  record,capture,observed,cp=self.fx;path=Path(record['files'][name]['local_path']);value=json.loads(path.read_text());fn(value);path.write_text(json.dumps(value));record['files'][name]['sha256']=f.sha(path)
  if name=='selected_checkpoint.json':observed['selected_checkpoint']=value
  else:observed['files'][name].update(text=path.read_text(),sha256=f.sha(path))
  self.sync()
 def qualify(self,task,record):return f.qualify_final(task,record,self.profile,self.w)
 def test_exact_actual2_qualify_and_reexport_preserves_all_evaluation_objects(self):
  qualified=[]
  for rid,record in self.manifest['records'].items():
   task=self.profile['rows'][rid]['task']
   if 'training_complete.json'not in record['files']:
    with self.assertRaises(ValueError):self.qualify(task,record)
    continue
   bound=self.qualify(task,record);qualified.append(rid)
   run=dict(id=rid,source_sha256=f.SOURCE,scientific_config_sha256=task['scientific_config_sha256'],evaluations=[])
   first,_=f.import_final(run,record,self.profile,self.w,lambda p,label:dict(file='original-evidence.json',sha256=f.sha(p)))
   again,_=f.import_final(first,record,self.profile,self.w,lambda p,label:dict(file='new-evidence.json',sha256=f.sha(p)))
   self.assertEqual(len(first['evaluations']),2);self.assertEqual(first['evaluations'],again['evaluations']);self.assertEqual(run['evaluations'],[]);self.assertTrue(bound['adequacy']['adequate'])
  self.assertEqual(set(qualified),{'recent_native_continuation__sheafstain_BCI_HER2_20261130','recent_native_continuation__sheafstain_MIST_ER_20261130'});self.assertNotIn('torch',f.__dict__)
 def test_missing_fourth_optimizer_branch_rejects(self):
  task,record=self.fixture();self.change('gate/smoke_receipt.json',lambda x:x['native_learned_evidence']['optimizers'].pop())
  with self.assertRaises(ValueError):self.qualify(task,record)
 def test_missing_rank_rng_rejects(self):
  task,record=self.fixture();self.change('gate/smoke_receipt.json',lambda x:x['native_learned_evidence']['rng_resume'].update(rank_states=3))
  with self.assertRaises(ValueError):self.qualify(task,record)
 def test_late_feature_probe_must_match_gated_teacher_and_native_batch(self):
  for change in [lambda x:x['late_feature_matching_probe']['rank_evidence'][0].update(teacher_before_sha256='0'*64),lambda x:x['late_feature_matching_probe']['rank_evidence'][0].update(batch_field_ids=[]),lambda x:x['late_feature_matching_probe'].update(checkpoint_writes=1)]:
   task,record=self.fixture();self.change('gate/smoke_receipt.json',change)
   with self.assertRaises(ValueError):self.qualify(task,record)
 def test_nonlearning_native_branch_rejects(self):
  task,record=self.fixture();gate=json.loads(Path(record['files']['gate/smoke_receipt.json']['local_path']).read_text());self.change('gate/resume_provenance.json',lambda x:x['native_learned_evidence']['optimizers'][2].update(learned_parameters_sha256=gate['native_learned_evidence']['optimizers'][2]['learned_parameters_sha256']))
  with self.assertRaises(ValueError):self.qualify(task,record)
 def test_partial_final_and_selected_checkpoint_swap_reject(self):
  for name,change in [('final_evaluation.json',lambda x:x['full_splits']['test'].update(n=1)),('selected_checkpoint.json',lambda x:x.update(sha256='1'*64))]:
   task,record=self.fixture();self.change(name,change)
   with self.assertRaises(ValueError):self.qualify(task,record)
 def test_insufficient_fresh_patience_and_changed_parent_prefix_reject(self):
  for transform in [lambda s:'\n'.join(s.splitlines()[:-1])+'\n',lambda s:' '+s]:
   task,record=self.fixture();r,c,o,cp=self.fx;path=Path(r['files']['history.jsonl']['local_path']);path.write_text(transform(path.read_text()));r['files']['history.jsonl']['sha256']=f.sha(path);o['files']['history.jsonl'].update(text=path.read_text(),sha256=f.sha(path));self.sync()
   with self.assertRaises(ValueError):self.qualify(task,record)
 def test_missing_typed_parent_migration_rejects(self):
  task,record=self.fixture();self.change('parent_selected_migration.json',lambda x:x.update(model_optimizer_EMA_LR_scheduler_sampler_RNG_reset=True))
  with self.assertRaises(ValueError):self.qualify(task,record)
 def test_wrong_source_rejects(self):
  task,record=self.fixture();self.change('training_source.json',lambda x:x.update(source_sha256='f'*64))
  with self.assertRaises(ValueError):self.qualify(task,record)
 def test_duplicate_allocation_event_cannot_inflate_reported_gpu_hours(self):
  task,record=self.fixture();r,c,o,cp=self.fx;name='allocation_time.jsonl';path=Path(r['files'][name]['local_path']);raw=path.read_text();path.write_text(raw+raw.splitlines()[-1]+'\n');r['files'][name]['sha256']=f.sha(path);o['files'][name].update(text=path.read_text(),sha256=f.sha(path));self.sync()
  with self.assertRaisesRegex(ValueError,'Unique actual four-GPU allocation'):self.qualify(task,record)

if __name__=='__main__':unittest.main()
