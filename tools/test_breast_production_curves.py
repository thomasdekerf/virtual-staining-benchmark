"""Curve-only proof controls; no model imports or benchmark data writes."""
import copy,json,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import breast_production_curves as f


class CurveOnlyBoundary(unittest.TestCase):
 def test_valid_history_changes_curves_only(self):
  with tempfile.TemporaryDirectory()as tmp:
   root=Path(tmp);path=root/'history.jsonl';path.write_text('{"step":2,"train":{"loss":0.4},"validation":{"lpips":0.5}}\n')
   run=dict(id='fixture',evaluations=[dict(id='published',rankable=True,metrics={'lpips':.3},as_of='published')],native_adequacy_verified=False,evaluation_complete=False,gate_passed=False,state='Queued')
   frozen=copy.deepcopy(run);bound=dict(paths={'history.jsonl':path},last_position=2,rows=[{}]);record={'captured_utc':'fixture'}
   with patch.object(f,'verify_record',return_value=bound):result,proof=f.import_curves(run,record,{'source':'a'*64},root)
   self.assertTrue(proof['eligible']);self.assertEqual(run,frozen)
   for key in frozen:self.assertEqual(result[key],frozen[key])
   self.assertEqual(result['curves']['val/lpips'],[[2.,.5]]);self.assertEqual(result['curve_source']['file'],'history.jsonl')
 def test_failed_or_missing_gate_leaves_every_field_unchanged(self):
  run={'id':'fixture','evaluations':[],'curves':{'val/lpips':[[2,.4]]},'gate_passed':False}
  for error in [ValueError('missing native gate'),FileNotFoundError('no production history')]:
   with self.subTest(error=type(error).__name__),patch.object(f,'verify_record',side_effect=error):
    result,proof=f.import_curves(run,{}, {},Path('/unused'));self.assertFalse(proof['eligible']);self.assertEqual(result,run)


class ActualProductionEvidence(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.workspace=Path(__file__).resolve().parents[2];cls.manifest_path=cls.workspace/'artifacts/breast_production_curves_20261130/raw/20261130T202403Z/manifest.json'
  if not cls.manifest_path.exists():raise unittest.SkipTest('Optional raw frozen-source artifacts absent in site-only checkout')
  cls.profiles=f.load_profiles(cls.workspace);cls.manifest=f.read(cls.manifest_path)
 def setUp(self):self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.folder=Path(self.tmp.name)
 def fixture(self,model='sheafstain'):
  profile=next(p for p in self.profiles.values()if model in p['models']);rid=next(r for r,b in profile['rows'].items()if b['task']['model']==model);record=copy.deepcopy(self.manifest['records'][rid]);capture=f.read(f.bound_file(record['capture'],self.workspace));observed=next(r for r in capture['records']if r['run_id']==rid)
  for name,row in record['files'].items():
   p=self.folder/name;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(f.bound_file(row,self.workspace).read_bytes());record['files'][name]={'local_path':str(p),'sha256':f.sha(p)}
  path=self.folder/'capture.json';record['capture']={'local_path':str(path)};self.fx=record,capture,observed,path;self.sync();t=profile['rows'][rid]['task'];run={'id':rid,'source_sha256':profile['source'],'scientific_config_sha256':t['scientific_config_sha256'],'evaluations':[]};return profile,record,run
 def sync(self):
  record,capture,observed,path=self.fx;path.write_text(json.dumps(capture));record['capture']['sha256']=f.sha(path)
 def change(self,name,fn):
  record,capture,observed,path=self.fx;p=Path(record['files'][name]['local_path']);x=json.loads(p.read_text());fn(x);p.write_text(json.dumps(x));record['files'][name]['sha256']=f.sha(p);observed['files'][name].update(text=p.read_text(),sha256=f.sha(p));self.sync()
 def test_actual33_have_only_source_bound_production_curves(self):
  eligible=[]
  for rid,record in self.manifest['records'].items():
   p=next(p for p in self.profiles.values()if rid in p['rows']);t=p['rows'][rid]['task'];run={'id':rid,'source_sha256':p['source'],'scientific_config_sha256':t['scientific_config_sha256'],'evaluations':[],'native_adequacy_verified':False};result,proof=f.import_curves(run,record,p,self.workspace)
   self.assertTrue(proof['eligible'],proof);self.assertEqual(result['evaluations'],[]);self.assertFalse(result['native_adequacy_verified']);self.assertTrue(result['curves']);eligible.append(rid)
  self.assertEqual(len(eligible),33);self.assertNotIn('torch',f.__dict__)
 def test_missing_real_gate_is_pending_not_promotion(self):
  p,record,run=self.fixture();record['files'].pop('gate/smoke_receipt.json');result,proof=f.import_curves(run,record,p,self.workspace);self.assertFalse(proof['eligible']);self.assertEqual(result,run)
 def test_wrong_source_is_rejected(self):
  p,record,run=self.fixture();self.change('training_source.json',lambda x:x.update(source_sha256='0'*64));result,proof=f.import_curves(run,record,p,self.workspace);self.assertFalse(proof['eligible']);self.assertIn('production source',proof['reason']);self.assertEqual(result,run)
 def test_technical_history_path_cannot_be_production(self):
  p,record,run=self.fixture();record0,capture,observed,path=self.fx;observed['files']['history.jsonl']['remote_path']=p['rows'][run['id']]['task']['smoke_run']+'/history.jsonl';self.sync();result,proof=f.import_curves(run,record,p,self.workspace);self.assertFalse(proof['eligible']);self.assertIn('Technical/foreign',proof['reason']);self.assertEqual(result,run)
 def test_private_FM_gradient_proof_required_for_sheaf(self):
  p,record,run=self.fixture();self.change('gate/smoke_receipt.json',lambda x:x['late_feature_matching_probe']['rank_evidence'][2].update(feature_upstream_gradient_finite_nonzero=False));result,proof=f.import_curves(run,record,p,self.workspace);self.assertFalse(proof['eligible']);self.assertIn('late-FM',proof['reason']);self.assertEqual(result,run)
 def test_partial_validation_row_is_rejected(self):
  p,record,run=self.fixture();rec,cap,obs,path=self.fx;hp=Path(record['files']['history.jsonl']['local_path']);rows=[json.loads(l)for l in hp.read_text().splitlines()];rows[-1]['validation']['samples']=9;hp.write_text(''.join(json.dumps(r)+'\n'for r in rows));record['files']['history.jsonl']['sha256']=f.sha(hp);obs['files']['history.jsonl'].update(text=hp.read_text(),sha256=f.sha(hp));self.sync();result,proof=f.import_curves(run,record,p,self.workspace);self.assertFalse(proof['eligible']);self.assertIn('Technical/partial',proof['reason']);self.assertEqual(result,run)


if __name__=='__main__':unittest.main()
