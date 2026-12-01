"""Metadata-only final controls; actual archived evidence is optional in CI."""
import copy,hashlib,json,sys,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import completed_breast_finals_v2 as f


class PublicationBoundary(unittest.TestCase):
 def test_only_exact25_can_leave_status_only(self):
  ids=sorted(f.expected_ids());p=dict(eligible_run_ids=ids+['other'],status_only_run_ids=ids+['other'],excluded_runs={'private':'kept'})
  after=f.admit_qualified(p,ids[:2]);self.assertEqual(after['excluded_runs'],p['excluded_runs']);self.assertEqual(p['status_only_run_ids'],ids+['other']);self.assertEqual(len(after['status_only_run_ids']),24)
  with self.assertRaises(ValueError):f.admit_qualified(p,['other'])
 def test_status_adapters_preserve_only_entire_qualified_objects(self):
  import breast_architecture_status as architecture,recent_breast_status as recent,reference_breast_status as reference
  for module,model,rid in [(architecture,'i2imamba','breast_native__i2imamba_MIST_HER2_20261130'),(recent,'m2plgan','recent_native_continuation__m2plgan_MIST_HER2_20261130'),(reference,'m2plgan','recent_native_continuation__m2plgan_IHC4BC_HER2_20261130')]:
   with self.subTest(model=model):
    task=dict(model=model,dataset='MIST',marker='HER2',run_dir='/run',source_sha256=getattr(module,'SOURCE',getattr(module,'SOURCE_SHA256','')),scientific_config_sha256='a'*64,full_split_counts={'train':3841},parent_checkpoint={'sha256':'b'*64},parent_selected_checkpoint={'sha256':'c'*64},parent_step=1,parent_public_run_id='parent',native_continuation=dict(original_reference_steps_per_epoch=500,reference_steps_per_epoch=3859))
    ev=dict(id='qualified-final',rankable=True,metrics={'lpips':.2},evidence={'file':'original.json','sha256':'f'*64},as_of='published')
    run=dict(id=rid,model=model,source_sha256=task['source_sha256'],scientific_config_sha256='a'*64,evaluations=[ev],native_adequacy_verified=True,evaluation_complete=True)
    rows={rid:dict(task=task,job='123_0',config=Path('/unused'),source=task['source_sha256'],horizon=80000,parent_run_id='parent')};snapshot={'targets':[dict(run_dir='/run',job_id='123_0',model=model,dataset='MIST',marker='HER2')]}
    published={(rid,ev['id']):copy.deepcopy(ev)}
    with patch.object(module,'apply_status'):
     self.assertEqual(module.integrate({'models':[]}, {rid:run},snapshot,{},rows,published_evaluations=published)[0]['evaluations'],[ev])
     with self.assertRaises(ValueError):module.integrate({'models':[]}, {rid:run},snapshot,{},rows)
     bad=copy.deepcopy(run);bad['evaluations'][0]['evidence']['file']='counterfeit.json'
     with self.assertRaises(ValueError):module.integrate({'models':[]}, {rid:bad},snapshot,{},rows,published_evaluations=published)


class ActualFrozenEvidence(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.workspace=Path(__file__).resolve().parents[2];cls.manifest_path=cls.workspace/f.ARTIFACT/'raw/20261201T091951Z/manifest.json'
  if not cls.manifest_path.exists():raise unittest.SkipTest('Optional full raw/source evidence absent in site-only checkout')
  cls.profiles=f.load_profiles(cls.workspace);cls.manifest=f.read(cls.manifest_path)
 def setUp(self):
  self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.folder=Path(self.tmp.name)
 def fixture(self,model='i2imamba',source_prefix=None):
  profile=next(p for p in self.profiles.values()if model in p['models']and(source_prefix is None or p['source'].startswith(source_prefix)));rid=next(r for r,b in profile['rows'].items()if b['task']['model']==model);record=copy.deepcopy(self.manifest['records'][rid]);capture=f.read(f.bound_file(record['capture'],self.workspace));observed=next(r for r in capture['records']if r['run_id']==rid)
  for name,row in record['files'].items():
   dest=self.folder/name;dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(f.bound_file(row,self.workspace).read_bytes());record['files'][name]=dict(local_path=str(dest),sha256=f.sha(dest))
  cp=self.folder/'capture.json';record['capture']=dict(local_path=str(cp));self.fx=(record,capture,observed,cp);self.sync();return profile,profile['rows'][rid]['task'],record
 def sync(self):
  record,capture,observed,cp=self.fx;cp.write_text(json.dumps(capture));record['capture']['sha256']=f.sha(cp)
 def change(self,name,fn):
  record,capture,observed,cp=self.fx;path=Path(record['files'][name]['local_path']);value=json.loads(path.read_text());fn(value);path.write_text(json.dumps(value));record['files'][name]['sha256']=f.sha(path)
  if name=='selected_checkpoint.json':observed['selected_checkpoint']=value
  else:observed['files'][name].update(text=path.read_text(),sha256=f.sha(path))
  self.sync()
 def test_actual_all25_qualify_and_reexport_preserves_whole_objects(self):
  results=[]
  for rid,record in self.manifest['records'].items():
   profile=next(p for p in self.profiles.values()if rid in p['rows']);task=profile['rows'][rid]['task'];b=f.qualify_final(task,record,profile,self.workspace)
   run=dict(id=rid,source_sha256=profile['source'],scientific_config_sha256=task['scientific_config_sha256'],evaluations=[])
   first,_=f.import_final(run,record,profile,self.workspace,lambda p,label:dict(file='first-evidence.json',sha256=f.sha(p)));self.assertEqual(run['evaluations'],[]);self.assertEqual(len(first['evaluations']),2);self.assertTrue(first['curves']);self.assertTrue(first['gate_passed']);self.assertFalse(first.get('native_gate_verification_pending',False))
   again,_=f.import_final(first,record,profile,self.workspace,lambda p,label:dict(file='later-evidence.json',sha256=f.sha(p)));self.assertEqual(first['evaluations'],again['evaluations']);results.append(b)
  self.assertEqual(len(results),25);self.assertNotIn('torch',f.__dict__)
 def test_reject_wrong_source(self):
  profile,task,record=self.fixture();self.change('training_source.json',lambda x:x.update(source_sha256='0'*64))
  with self.assertRaisesRegex(ValueError,'source/world'):f.qualify_final(task,record,profile,self.workspace)
 def test_reject_partial_final(self):
  profile,task,record=self.fixture();self.change('final_evaluation.json',lambda x:x['full_splits']['test'].update(n=1))
  with self.assertRaisesRegex(ValueError,'Partial'):f.qualify_final(task,record,profile,self.workspace)
 def test_reject_missing_four_rank_gate(self):
  profile,task,record=self.fixture();self.change('gate/smoke_receipt.json',lambda x:x['native_learned_evidence']['generator']['rng_resume'].update(rank_states=3))
  with self.assertRaisesRegex(ValueError,'four actual'):f.qualify_final(task,record,profile,self.workspace)
 def test_reject_selected_checkpoint_swap(self):
  profile,task,record=self.fixture();self.change('selected_checkpoint.json',lambda x:x.update(sha256='1'*64))
  with self.assertRaisesRegex(ValueError,'selected source-bound'):f.qualify_final(task,record,profile,self.workspace)
 def test_reject_insufficient_native_patience(self):
  profile,task,record=self.fixture();r,c,o,cp=self.fx;p=Path(r['files']['history.jsonl']['local_path']);p.write_text('\n'.join(p.read_text().splitlines()[:-1])+'\n');r['files']['history.jsonl']['sha256']=f.sha(p);o['files']['history.jsonl'].update(text=p.read_text(),sha256=f.sha(p));self.sync()
  with self.assertRaisesRegex(ValueError,'native horizon'):f.qualify_final(task,record,profile,self.workspace)
 def test_reject_Uformer_capacity_trimming(self):
  profile,task,record=self.fixture('uformer');self.change('gate/smoke_receipt.json',lambda x:x['native_learned_evidence']['generator'].update(registered_parameters=50880945))
  with self.assertRaisesRegex(ValueError,'capacity'):f.qualify_final(task,record,profile,self.workspace)
 def test_reject_reference_IHC_parent_history_change(self):
  profile,task,record=self.fixture('m2plgan','6043');r,c,o,cp=self.fx;p=Path(r['files']['history.jsonl']['local_path']);p.write_text(' '+p.read_text());r['files']['history.jsonl']['sha256']=f.sha(p);o['files']['history.jsonl'].update(text=p.read_text(),sha256=f.sha(p));self.sync()
  with self.assertRaisesRegex(ValueError,'parent validation history'):f.qualify_final(task,record,profile,self.workspace)
 def test_reject_changed_parent_history_prefix(self):
  profile,task,record=self.fixture('m2plgan');r,c,o,cp=self.fx;p=Path(r['files']['history.jsonl']['local_path']);p.write_text(' '+p.read_text());r['files']['history.jsonl']['sha256']=f.sha(p);o['files']['history.jsonl'].update(text=p.read_text(),sha256=f.sha(p));self.sync()
  with self.assertRaisesRegex(ValueError,'parent validation history'):f.qualify_final(task,record,profile,self.workspace)


if __name__=='__main__':unittest.main()
