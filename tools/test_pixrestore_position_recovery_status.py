"""A historical metric cannot authorize an arbitrary selected checkpoint step."""
import copy,json,unittest
from pathlib import Path
import pixrestore_position_recovery_status as p

class HistoricalPositionBoundary(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.workspace=Path(__file__).resolve().parents[2];cls.base=cls.workspace/'artifacts/breast_pixrestore_position_recovery_20261201'
  if not(cls.base/'prepared/campaign.json').exists():raise unittest.SkipTest('Private immutable source packet absent from site-only checkout')
  cls.plan=p.read(cls.base/'prepared/campaign.json')
 def fixture(self):
  import yaml
  task=copy.deepcopy(self.plan['tasks'][0]);cfg=yaml.safe_load((self.base/'prepared/configs'/Path(task['config']).name).read_text());e=cfg['native_continuation']['selected_position_evidence'];return task,cfg,e
 def test_all_ten_unique_historical_positions_match_bound_selected_sha(self):
  import yaml
  for t in self.plan['tasks']:
   cfg=yaml.safe_load((self.base/'prepared/configs'/Path(t['config']).name).read_text())
   p.verify_historical_position(t,cfg,cfg['native_continuation']['selected_position_evidence'],self.base/'prepared')
 def test_position_metric_selected_sha_and_source_hash_changes_rejected(self):
  for field in ['selected_global_step','selected_metric','selected_checkpoint_sha256','history_sha256','history_row_line_sha256','schema']:
   with self.subTest(field=field):
    t,c,e=self.fixture();e[field]=e[field]+1 if isinstance(e[field],(int,float))else'0'*64
    with self.assertRaises((ValueError,KeyError)):p.verify_historical_position(t,c,e,self.base/'prepared')
 def test_null_or_changed_task_position_is_rejected(self):
  for value in [None,1,96000.0]:
   t,c,e=self.fixture();t['parent_best_step']=value
   with self.assertRaises(ValueError):p.verify_historical_position(t,c,e,self.base/'prepared')
 def test_actual_release_keeps_native_recipe_and_all_old_parent_identities(self):
  release=self.base/'deployment/release_receipt.json'
  if not release.exists():self.skipTest('Actual release has not occurred')
  rows=p.reviewed(self.base/'prepared/campaign.json',self.base/'independent_source_review.json',release,self.workspace)
  self.assertEqual(len(rows),10)
  self.assertTrue(all(b['task']['logical_models_added']==0 for b in rows.values()))

if __name__=='__main__':unittest.main()
