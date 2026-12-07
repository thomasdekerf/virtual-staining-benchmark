"""Bounded metadata, preservation, privacy and exact native asset admission."""
import copy
import ast
import json
import os
import re
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import native_palette_quality as m
import publication_policy

SITE = Path(__file__).resolve().parents[1]
WORKSPACE = Path(os.environ.get('VIRTUAL_STAINING_WORKSPACE', SITE.parent))


class NativePaletteQuality(unittest.TestCase):
    def seeded_site(self, directory):
        """Use committed public assets, including in a private-evidence-free CI clone."""
        site=Path(directory)
        source=SITE/'dist'/m.PREFIX
        self.assertTrue(source.is_dir(),'The reviewed public quality assets must be committed with the site')
        shutil.copytree(source,site/'dist'/m.PREFIX)
        return site

    def runs(self):
        value=m.load_fixture();result={}
        for rid in m.EXPECTED:
            run=json.loads((SITE/'dist/data/runs'/f'{rid}.json').read_text())
            row=next(x for x in value['quality_packet']['runs'] if x['run_id']==rid)
            original=value['original_galleries'][rid]
            self.assertIn(run['gallery'],[original,original+m.gallery_entries(row)])
            run['gallery']=copy.deepcopy(original)
            if 'image_count' in run:run['image_count']=len(original)
            result[rid]=run
        return result

    def test_exact_native_public_scope_and_no_score_import(self):
        value = m.load_fixture()
        self.assertEqual(len(value['assets']),39)
        self.assertEqual(sum(r['pilot_n'] for r in value['quality_packet']['runs']),12)
        for row in value['quality_packet']['runs']:
            self.assertTrue(row['pilot_only'])
            self.assertFalse(row['benchmark_score_import'])
            self.assertEqual([x['dataset_index'] for x in row['examples']],[4*i for i in range(row['pilot_n'])])

    def test_idempotent_append_preserves_old_scores_curves_images_and_global_gallery(self):
        runs=self.runs();original=copy.deepcopy(runs)
        with tempfile.TemporaryDirectory() as td:
            site=self.seeded_site(td);(site/'dist/data').mkdir(parents=True)
            gallery=site/'dist/data/prediction-gallery.json';gallery.write_bytes(b'{"original_dataset_gallery":true}\n');old_global=gallery.read_bytes()
            first=m.integrate(site,WORKSPACE,runs)
            self.assertEqual(runs,original)
            self.assertEqual(first['evaluations'],[])
            self.assertEqual(first['public_audit']['new_benchmark_evaluations'],0)
            self.assertEqual(first['public_audit']['illustrative_VAL_pairs'],12)
            merged=copy.deepcopy(runs);merged.update(first['run_updates'])
            second=m.integrate(site,WORKSPACE,merged)
            self.assertEqual(first,second)
            self.assertEqual(gallery.read_bytes(),old_global)
            for rid,old in original.items():
                result=first['run_updates'][rid]
                self.assertEqual(result['gallery'][:len(old['gallery'])],old['gallery'])
                for key in ['evaluations','curves','curve_counts','distributions']:
                    self.assertEqual(result[key],old[key])
                additions=result['gallery'][len(old['gallery']):]
                self.assertEqual(len(additions),m.EXPECTED[rid]['n'])
                for item in additions:
                    self.assertEqual(item['kind'],'native_validation_quality_pilot')
                    self.assertEqual(item['split'],'val')
                    self.assertTrue(item['illustrative_only'])
            assets=list((site/'dist/assets/native_palette_quality').rglob('*'))
            self.assertEqual(sum(p.is_file() for p in assets),39)

    def test_changed_original_gallery_score_or_curve_fails_closed(self):
        rid=next(iter(m.EXPECTED))
        mutations=[lambda r:r[rid]['gallery'][0].update(gt='changed'),
                   lambda r:r[rid]['evaluations'][0]['metrics'].update(lpips=.123),
                   lambda r:r[rid]['curves'].update(foreign=[[1,9.0]]),
                   lambda r:r[rid].update(datasets=['BCI'])]
        for mutate in mutations:
            with self.subTest(mutate=mutate),tempfile.TemporaryDirectory() as td:
                runs=self.runs();mutate(runs)
                with self.assertRaises(ValueError):m.integrate(Path(td),WORKSPACE,runs)

    def test_foreign_checkpoint_subset_or_asset_path_is_not_an_exception(self):
        original=json.loads(m.FIXTURE.read_text())
        mutations=[lambda v:v['quality_packet']['runs'][0].update(checkpoint_sha256='0'*64),
                   lambda v:v['quality_packet']['runs'][0]['examples'][0].update(dataset_index=1),
                   lambda v:v['quality_packet']['runs'][0].update(benchmark_score_import=True),
                   lambda v:v['assets'].update({'../escape.png':{'sha256':'0'*64,'bytes':1}})]
        for mutate in mutations:
            with self.subTest(mutate=mutate),tempfile.TemporaryDirectory() as td:
                value=copy.deepcopy(original);mutate(value);p=Path(td)/'fixture.json';p.write_text(json.dumps(value))
                with patch.object(m,'FIXTURE',p),patch.object(m,'FIXTURE_SHA256',m.sha(p)):
                    with self.assertRaises(ValueError):m.load_fixture()

    def test_changed_existing_public_asset_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as td:
            site=self.seeded_site(td);runs=self.runs();m.integrate(site,WORKSPACE,runs)
            target=next((site/'dist/assets/native_palette_quality').rglob('*.png'));target.write_bytes(b'changed')
            with self.assertRaises(ValueError):m.integrate(site,WORKSPACE,runs)
            self.assertEqual(target.read_bytes(),b'changed')

    def test_browser_export_separates_metadata_hours_from_historical_metric_hours(self):
        source=(SITE/'dist/app.js').read_text()
        body=source.split('function exportRows(){',1)[1].split('\n}',1)[0]
        match=re.search(r'const lines=\[\[(.*?)\.\.\.keys',body)
        self.assertIsNotNone(match)
        metadata=ast.literal_eval('['+match.group(1).rstrip(',')+']')
        headers=metadata+['training_hours','lpips']
        self.assertEqual(len(headers),len(set(headers)))
        self.assertEqual(metadata[-1],'run_training_hours')
        self.assertIn('r.training_hours,...keys.map(k=>e?.metrics[k])',body)

    def test_all_39_reviewed_assets_survive_real_publication_policy(self):
        with tempfile.TemporaryDirectory() as td:
            site=self.seeded_site(td);dist=site/'dist';data=dist/'data';(data/'runs').mkdir(parents=True)
            (dist/'downloads').mkdir()
            result=m.integrate(site,WORKSPACE,self.runs());runs=result['run_updates']
            documents={
                'index.json':{'runs':list(runs.values()),'models':[{'id':'palette','name':'Palette','family':'Published image-to-image translation model'}],'datasets':[],'audit':{}},
                'prediction-gallery.json':{'datasets':[]},
                'refresh-provenance.json':{'original_ranked_rows_preserved':0,'original_score_fingerprints':[],'sources':[]},
                'reconciliation.json':{},
                'deferred-training.json':{'runs':[]},
                'training-audit.json':{'runs':[],'blocked':{'reason':'public-fixture'}},
            }
            for name,value in documents.items():(data/name).write_text(json.dumps(value))
            for rid,value in runs.items():(data/'runs'/f'{rid}.json').write_text(json.dumps(value))
            publication_policy.apply_policy(dist)
            fixture=m.load_fixture()
            for name,row in fixture['assets'].items():
                path=dist/m.PREFIX/name
                self.assertTrue(path.is_file(),name)
                self.assertEqual(m.sha(path),row['sha256'])


if __name__=='__main__':unittest.main()
