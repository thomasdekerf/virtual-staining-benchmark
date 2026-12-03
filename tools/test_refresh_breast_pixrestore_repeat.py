"""Repeated export must preserve finals without relaxing execution-only guards."""
import ast
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import unittest
from refresh_breast_campaigns import partition_qualified_pixrestore_status, ranked
import pixrestore_position_recovery_status as status


def fixture():
    rid='pixrestore_selected_position_recovery__pixrestore_BCI_HER2_20261201'
    task=dict(public_run_id=rid,model='pixrestore',dataset='BCI',marker='HER2',source_sha256=status.SOURCE,
        config_sha256='a'*64,scientific_config_sha256='b'*64,run_dir='/exact/reviewed/run',
        full_split_counts=dict(train=3311,val=585,test=977),manifest_sha256=dict(val='c'*64,test='d'*64))
    run=dict(id=rid,model='pixrestore',datasets=['BCI'],marker='HER2',source_sha256=status.SOURCE,
        config_sha256=task['config_sha256'],scientific_config_sha256=task['scientific_config_sha256'],
        training_job='1695083_0',full_evaluation_source_sha256=status.SOURCE,checkpoint_sha256='e'*64,
        native_adequacy_verified=True,evaluation_complete=True,training_complete=True,gate_passed=True,
        evaluations=[],curves={'sentinel':[[1,.5]]},gallery=[{'original':'preserved'}],notes='Preserve whole object')
    for split in ['val','test']:
        n=task['full_split_counts'][split]
        run['evaluations'].append(dict(id='published-'+split,split=split,dataset='BCI',marker='HER2',n=n,
            rankable=True,partial=False,manifest_sha256=task['manifest_sha256'][split],checkpoint_sha256='e'*64,
            training_source_sha256=status.SOURCE,evaluation_source_sha256=status.SOURCE,
            metrics={'psnr':22.,'ssim':.6,'lpips':.3},coverage={'psnr':n,'ssim':n,'lpips':n},
            evidence={'file':'whole-original-payload','sha256':'f'*64}))
    rows={rid:dict(task=task,job=run['training_job'])}
    snapshot={'targets':[dict(run_dir=task['run_dir'],job_id=run['training_job'],model='pixrestore',dataset='BCI',marker='HER2')]}
    return rid,rows,{rid:run},ranked({'runs':[run]}),snapshot


class RepeatRefresh(unittest.TestCase):
    def test_repeat_export_preserves_entire_ranked_run_and_never_calls_status_adapter_for_it(self):
        rid,rows,known,published,snapshot=fixture();original=copy.deepcopy(known)
        for _ in range(2):
            pending,preserved=partition_qualified_pixrestore_status(rows,known,published)
            self.assertEqual(pending,{})
            self.assertEqual(status.integrate({'models':[]},known,snapshot,{},pending),[])
            self.assertIs(preserved[rid],known[rid]);self.assertEqual(preserved,original)
        self.assertEqual(known,original)

    def test_incomplete_foreign_partial_or_changed_published_payloads_still_reach_original_rejection(self):
        changes=[lambda r:r.update(source_sha256='0'*64),lambda r:r.update(config_sha256='0'*64),
            lambda r:r.update(scientific_config_sha256='0'*64),lambda r:r.update(training_job='foreign'),
            lambda r:r.update(full_evaluation_source_sha256='0'*64),
            *[lambda r,k=k:r.update({k:False})for k in ['native_adequacy_verified','evaluation_complete','training_complete','gate_passed']],
            lambda r:r['evaluations'].pop(),lambda r:r['evaluations'][0].update(partial=True),
            lambda r:r['evaluations'][0].update(n=1),lambda r:r['evaluations'][0].update(evaluation_source_sha256='0'*64),
            lambda r:r['evaluations'][0]['coverage'].update(psnr=1),
            lambda r:r['evaluations'][0]['metrics'].update(psnr=999.),
            lambda r:r['evaluations'][0].update(manifest_sha256='0'*64)]
        for index,change in enumerate(changes):
            with self.subTest(case=index):
                rid,rows,known,published,snapshot=fixture();change(known[rid]);original=copy.deepcopy(known)
                pending,preserved=partition_qualified_pixrestore_status(rows,known,published)
                self.assertEqual(preserved,{});self.assertEqual(pending,rows)
                with self.assertRaisesRegex(ValueError,'Execution-only recovery cannot authorize scores'):
                    status.integrate({'models':[]},known,snapshot,{},pending)
                self.assertEqual(known,original)

    def test_complete_flags_without_published_evidence_or_reviewed_source_cannot_bypass(self):
        rid,rows,known,published,_=fixture()
        for proof in [{},{key:value for key,value in published.items()if key[1].endswith('val')}]:
            pending,preserved=partition_qualified_pixrestore_status(rows,known,proof)
            self.assertEqual(preserved,{});self.assertEqual(pending,rows)
        rows[rid]['task']['source_sha256']='0'*64
        pending,preserved=partition_qualified_pixrestore_status(rows,known,published)
        self.assertEqual(preserved,{});self.assertEqual(pending,rows)

    def test_only_partitioned_status_call_changes_and_strict_all_ten_final_replay_stays_byte_identical(self):
        workspace=Path(__file__).resolve().parents[2]
        original=workspace/'artifacts/publication_20261203_morning/refresh_breast_campaigns_before_pixrestore_refresh_fix.py'
        if not original.exists():self.skipTest('Historical private author snapshot absent')
        live=Path(__file__).with_name('refresh_breast_campaigns.py').read_text();before=original.read_text()
        # Preserve the historical exact-delta proof against its frozen b102
        # successor; the later MIST/PR hook has its own supplemental review.
        frozen=workspace/'artifacts/breast_expansion_20261203/current_completion/website_publication/refresh_breast_campaigns_b102.py'
        if not frozen.exists():self.skipTest('Historical reviewed b102 successor absent')
        self.assertEqual(hashlib.sha256(frozen.read_bytes()).hexdigest(),'b102ef80051c57cacdd7edc434bf5b64f7d1dfac3388a43204b4b577c34f5b06')
        current=frozen.read_text()
        start='    if pixrestore_position_finals_manifest:';end='    require(updates,'
        self.assertEqual(current[current.index(start):current.index(end)],before[before.index(start):before.index(end)])
        live_end=live.index('    if original_mist_pr_review:',live.index(start))
        self.assertEqual(live[live.index(start):live_end],current[current.index(start):current.index(end)])
        self.assertIn('status_rows,preserved=partition_qualified_pixrestore_status(rows,known,before)',current)
        self.assertIn("require(not preserved or pixrestore_position_finals_manifest is not None",current)
        # Outside the one status branch and new partition helper all execution is unchanged.
        node=lambda text:next(n for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)and n.name=='refresh')
        old_tree=node(before);new_tree=node(current)
        old_branch=next(i for i,n in enumerate(old_tree.body)if isinstance(n,ast.If)and 'pixrestore_position_recovery_campaign' in ast.unparse(n.test))
        new_branch=next(i for i,n in enumerate(new_tree.body)if isinstance(n,ast.If)and 'pixrestore_position_recovery_campaign' in ast.unparse(n.test))
        del old_tree.body[old_branch];del new_tree.body[new_branch]
        self.assertEqual(ast.dump(new_tree),ast.dump(old_tree))


class ActualPublishedFinals(unittest.TestCase):
    def test_all_ten_published_objects_are_preserved_and_full_raw_final_replays(self):
        import pixrestore_breast_finals as finals
        workspace=Path(__file__).resolve().parents[2]
        path=workspace/finals.ARTIFACT/'raw/20261202T081629Z/manifest.json'
        if not path.exists():self.skipTest('Private actual raw/source evidence absent')
        profile=finals.load_profiles(workspace)[finals.SOURCE];rows=profile['rows'];raw=finals.read(path)
        known={rid:finals.read(workspace/'benchmark-site/dist/data/runs'/f'{rid}.json')for rid in rows}
        original=copy.deepcopy(known)
        published=ranked(json.loads(subprocess.check_output(['git','-C',str(workspace/'benchmark-site'),'show','HEAD:dist/data/index.json'])))
        for _ in range(2):
            pending,preserved=partition_qualified_pixrestore_status(rows,known,published)
            self.assertEqual(pending,{});self.assertEqual(preserved,original);self.assertEqual(len(preserved),10)
        for rid,run in preserved.items():
            replay,_=finals.import_final(run,raw['records'][rid],profile,workspace,
                lambda p,label:dict(file=str(p.relative_to(workspace)),sha256=finals.sha(p)))
            self.assertEqual(replay['evaluations'],original[rid]['evaluations'])
        self.assertEqual(known,original)


if __name__=='__main__':unittest.main()
