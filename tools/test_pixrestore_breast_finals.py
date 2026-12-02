"""Actual PixRestore finals and source-bound tamper controls; no ML imports."""
import copy,json,tempfile,unittest
from pathlib import Path
import pixrestore_breast_finals as f


class Scope(unittest.TestCase):
 def test_only_exact_ten_current_position_recoveries_can_leave_status_only(self):
  ids=sorted(f.expected_ids());self.assertEqual(len(ids),10)
  policy=dict(eligible_run_ids=ids+['old_f518'],status_only_run_ids=ids+['old_f518'])
  out=f.admit_qualified(policy,ids);self.assertEqual(out['status_only_run_ids'],['old_f518']);self.assertEqual(len(policy['status_only_run_ids']),11)
  with self.assertRaises(ValueError):f.admit_qualified(policy,['old_f518'])


class Actual(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.w=Path(__file__).resolve().parents[2];cls.manifest_path=cls.w/f.ARTIFACT/'raw/20261202T081629Z/manifest.json'
  if not cls.manifest_path.exists():raise unittest.SkipTest('Private actual raw/source evidence absent from site-only checkout')
  cls.profile=f.load_profiles(cls.w)[f.SOURCE];cls.manifest=f.read(cls.manifest_path)
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.folder=Path(self.tmp.name)
 def fixture(self):
  rid='pixrestore_selected_position_recovery__pixrestore_BCI_HER2_20261201';record=copy.deepcopy(self.manifest['records'][rid]);capture=f.read(f.bound_file(record['capture'],self.w));observed=next(r for r in capture['records']if r['run_id']==rid)
  for name,row in record['files'].items():
   dest=self.folder/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.bound_file(row,self.w).read_bytes());record['files'][name]=dict(local_path=str(dest),sha256=f.sha(dest))
  cp=self.folder/'capture.json';record['capture']=dict(local_path=str(cp));self.fx=record,capture,observed,cp;self.current_profile=copy.deepcopy(self.profile);self.sync();return self.profile['rows'][rid]['task'],record
 def sync(self):
  record,capture,observed,cp=self.fx;cp.write_text(json.dumps(capture));record['capture']['sha256']=f.sha(cp)
 def change(self,name,fn,*,capsule=False):
  record,capture,observed,cp=self.fx;path=Path(record['files'][name]['local_path']);value=json.loads(path.read_text());fn(value);path.write_text(json.dumps(value));record['files'][name]['sha256']=f.sha(path)
  if name=='selected_checkpoint.json':observed['selected_checkpoint']=value
  else:observed['files'][name].update(text=path.read_text(),sha256=f.sha(path))
  if capsule:self.current_profile['supplement']['runs'][observed['run_id']][name].update(text=path.read_text(),sha256=f.sha(path))
  self.sync()
 def qualify(self,task,record):return f.qualify_final(task,record,self.current_profile,self.w)
 def test_all_ten_actual_finals_and_whole_object_reexport(self):
  self.assertEqual(set(self.manifest['records']),f.expected_ids())
  for rid,record in self.manifest['records'].items():
   task=self.profile['rows'][rid]['task'];b=f.qualify_final(task,record,self.profile,self.w)
   self.assertEqual(b['status']['step'],266000);self.assertEqual(b['adequacy']['post_horizon_continuation_checks'],8)
   run=dict(id=rid,source_sha256=f.SOURCE,scientific_config_sha256=task['scientific_config_sha256'],evaluations=[])
   first,_=f.import_final(run,record,self.profile,self.w,lambda p,label:dict(file='original-evidence.json',sha256=f.sha(p)))
   again,_=f.import_final(first,record,self.profile,self.w,lambda p,label:dict(file='fresh-evidence.json',sha256=f.sha(p)))
   self.assertEqual(len(first['evaluations']),2);self.assertEqual(first['evaluations'],again['evaluations']);self.assertEqual(run['evaluations'],[]);self.assertFalse(first['actual_selected_parent_position_verification_pending'])
  self.assertNotIn('torch',f.__dict__)
 def test_missing_fourth_rank_rng_rejects(self):
  task,record=self.fixture();self.change('gate/smoke_receipt.json',lambda x:x['native_learned_evidence']['rng_resume'].update(rank_states=3))
  with self.assertRaises(ValueError):self.qualify(task,record)
 def test_full_capacity_and_actual_adam_ownership_are_required(self):
  for mutation in [lambda e:e.update(registered_parameters=53274219),lambda e:e['optimizers'][0].update(parameter_tensors=308),lambda e:e['unoptimized_parameter_names'].append('net.unowned_new_weight')]:
   task,record=self.fixture();self.change('gate/smoke_receipt.json',lambda x:mutation(x['native_learned_evidence']))
   with self.assertRaises(ValueError):self.qualify(task,record)
 def test_router_values_and_every_branch_must_remain_exact(self):
  for mutation in [lambda e:e['native_fixed_router'].update(requires_grad=True),lambda e:e['native_fixed_router'].update(parameters_sha256='1'*64),lambda e:e['fixed_router_branch_sha256'].update(model='1'*64)]:
   task,record=self.fixture();self.change('gate/smoke_receipt.json',lambda x:mutation(x['native_learned_evidence']))
   with self.assertRaises(ValueError):self.qualify(task,record)
 def test_ema_must_resume_real_updates(self):
  task,record=self.fixture();gate=json.loads(Path(record['files']['gate/smoke_receipt.json']['local_path']).read_text())
  self.change('gate/resume_provenance.json',lambda x:x['native_learned_evidence']['ema'].update(learned_parameters_sha256=gate['native_learned_evidence']['ema']['learned_parameters_sha256']))
  with self.assertRaisesRegex(ValueError,'EMA must learn'):self.qualify(task,record)
 def test_selected_parent_serialized_position_and_metric_not_only_history(self):
  for change in [lambda p:p.update(actual_serialized_global_step=None),lambda p:p.update(actual_serialized_global_step=96001),lambda p:p.update(actual_serialized_best_metric=.123),lambda p:p.update(selected_checkpoint_sha256='1'*64)]:
   task,record=self.fixture();self.change('parent_selected_migration.json',lambda x:change(x['selected_position_proof']),capsule=True)
   with self.assertRaisesRegex(ValueError,'serialized selected-parent'):self.qualify(task,record)
 def test_parent_full_topology_and_dino_match_gate(self):
  for mutation in [lambda p:p['native_topology']['state_rows'].pop('net.feat_rope.freqs_cos'),lambda p:p['native_learned_evidence']['fixed_teacher'].update(parameter_sha256='1'*64)]:
   task,record=self.fixture();self.change('parent_last_migration.json',mutation,capsule=True)
   with self.assertRaises(ValueError):self.qualify(task,record)
 def test_selected_swap_partial_split_and_wrong_cache_reject(self):
  for name,change in [('selected_checkpoint.json',lambda x:x.update(sha256='1'*64)),('final_evaluation.json',lambda x:x['full_splits']['test'].update(n=1)),('heldout_test_cache.json',lambda x:x['identity'].update(checkpoint_sha256='1'*64))]:
   task,record=self.fixture();self.change(name,change)
   with self.assertRaises(ValueError):self.qualify(task,record)
 def test_missing_fresh_eighth_check_and_changed_original_prefix_reject(self):
  for transform in [lambda s:'\n'.join(s.splitlines()[:-1])+'\n',lambda s:' '+s]:
   task,record=self.fixture();r,c,o,cp=self.fx;path=Path(r['files']['history.jsonl']['local_path']);path.write_text(transform(path.read_text()));r['files']['history.jsonl']['sha256']=f.sha(path);o['files']['history.jsonl'].update(text=path.read_text(),sha256=f.sha(path));self.sync()
   with self.assertRaises(ValueError):self.qualify(task,record)
 def test_wrong_source_and_nonconstant_lr_are_not_admitted(self):
  task,record=self.fixture();self.change('training_source.json',lambda x:x.update(source_sha256='f'*64))
  with self.assertRaises(ValueError):self.qualify(task,record)
  task,record=self.fixture();self.change('gate/smoke_receipt.json',lambda x:x['native_learned_evidence']['optimizers'][0].update(learning_rates=[0.]))
  with self.assertRaises(ValueError):self.qualify(task,record)
 def test_duplicate_allocation_cannot_inflate_gpu_hours(self):
  task,record=self.fixture();r,c,o,cp=self.fx;path=Path(r['files']['allocation_time.jsonl']['local_path']);raw=path.read_text();path.write_text(raw+raw.splitlines()[-1]+'\n');r['files']['allocation_time.jsonl']['sha256']=f.sha(path);o['files']['allocation_time.jsonl'].update(text=path.read_text(),sha256=f.sha(path));self.sync()
  with self.assertRaisesRegex(ValueError,'Unique actual four-GPU allocation'):self.qualify(task,record)


if __name__=='__main__':unittest.main()
