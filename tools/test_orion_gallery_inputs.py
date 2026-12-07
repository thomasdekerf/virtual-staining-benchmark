"""Native field admission and tightly scoped legacy prediction identity tests."""
import copy
import json
from pathlib import Path
import unittest
import orion_gallery_inputs as m

SITE=Path(__file__).resolve().parents[1]


class OrionInputs(unittest.TestCase):
    def gallery(self):return json.loads((SITE/'dist/data/prediction-gallery.json').read_text())
    def recovered(self):
        gallery=m.integrate(self.gallery());dataset=next(d for d in gallery['datasets']if d['id']=='orion')
        field=dataset['fields'][0];prediction=next(p for p in field['predictions']if p.get('available'))
        model=next(r for r in dataset['models']if r['id']==prediction['model'])
        return gallery,dataset,field,model,prediction

    def test_exact_native_ten_fields_and_no_model_inference(self):
        value=m.load_input();self.assertEqual(len(value['fields']),10);self.assertEqual(len(value['assets']),190)
        self.assertTrue(value['CPU_only']);self.assertFalse(value['new_model_construction_or_inference'])
        self.assertEqual(sum(len(r['legacy_prediction_bindings'])for r in value['fields'].values()),76)
        for row in value['fields'].values():self.assertEqual(len(row['input']['channels']),17)

    def test_input_recovery_preserves_all_original_target_and_prediction_objects(self):
        before=self.gallery();after=m.integrate(before);self.assertEqual(m.integrate(after),after)
        for old,new in zip(before['datasets'],after['datasets']):
            if old['id']!='orion':self.assertEqual(old,new);continue
            self.assertEqual(old['models'],new['models'])
            for a,b in zip(old['fields'],new['fields']):
                self.assertEqual(a['target'],b['target']);self.assertEqual(a['predictions'],b['predictions']);self.assertEqual(a['target_id'],b['target_id'])
                self.assertTrue(b['input']['available']);self.assertTrue(m.validate_recovered_input(new,b))

    def test_all_76_original_cached_predictions_have_exact_field_proof_without_invented_input_hashes(self):
        gallery=m.integrate(self.gallery());total=0
        dataset=next(d for d in gallery['datasets']if d['id']=='orion');models={r['id']:r for r in dataset['models']}
        for field in dataset['fields']:
            for prediction in field['predictions']:
                if not prediction.get('available'):continue
                self.assertIsNone(prediction['input_sha256']);self.assertTrue(m.recovered_legacy_prediction(dataset,field,models[prediction['model']],prediction));total+=1
        self.assertEqual(total,76)

    def test_changed_field_checkpoint_target_image_and_cache_proofs_fail_closed(self):
        for key in ['field_id','run_id','checkpoint_sha256','target_sha256','sha256','pixels_sha256']:
            with self.subTest(key=key):
                _,dataset,field,model,prediction=self.recovered();prediction[key]='foreign'
                self.assertFalse(m.recovered_legacy_prediction(dataset,field,model,prediction))
        for key in ['test_index','manifest_sha256','ordered_identity_rows_sha256','selected_evaluation_sha256','source_panel_sha256','target_path']:
            with self.subTest(key=key):
                _,dataset,field,model,prediction=self.recovered();prediction['cache_identity_proof'][key]='foreign'
                self.assertFalse(m.recovered_legacy_prediction(dataset,field,model,prediction))

    def test_no_general_missing_input_or_foreign_dataset_exception(self):
        for mutate in [lambda d,f,p:d.update(id='BCI'),lambda d,f,p:d.update(manifest_sha256='0'*64),lambda d,f,p:f['input'].update(recovery_profile='foreign'),lambda d,f,p:f['input'].update(sha256='0'*64),lambda d,f,p:f.update(index=1),lambda d,f,p:p.pop('input_sha256'),lambda d,f,p:p.update(input_sha256='0'*64),lambda d,f,p:f['input']['recovered_legacy_prediction_bindings'].clear()]:
            _,dataset,field,model,prediction=self.recovered();mutate(dataset,field,prediction)
            self.assertFalse(m.recovered_legacy_prediction(dataset,field,model,prediction))

    def test_changed_original_prediction_or_chemical_reference_blocks_admission(self):
        gallery=self.gallery();dataset=next(d for d in gallery['datasets']if d['id']=='orion');field=dataset['fields'][0]
        prediction=next(p for p in field['predictions']if p.get('available'));prediction['source']='changed original evidence'
        with self.assertRaises(ValueError):m.integrate(gallery)
        gallery=self.gallery();dataset=next(d for d in gallery['datasets']if d['id']=='orion');dataset['fields'][0]['target']['sha256']='0'*64
        with self.assertRaises(ValueError):m.integrate(gallery)


if __name__=='__main__':unittest.main()
