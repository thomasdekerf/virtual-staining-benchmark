"""Selected state, fixed field and marker-bound qualitative gallery controls."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock
import breast_gallery_recovery as m

SITE=Path(__file__).resolve().parents[1]

class BreastGalleryRecovery(unittest.TestCase):
    def gallery(self):return json.loads((SITE/'dist/data/prediction-gallery.json').read_text())
    def recovered(self):return m.integrate(self.gallery())

    def test_exact_native_nine_groups_no_training_or_scoring(self):
        value=m.load_input();self.assertEqual(set(value['groups']),m.GROUPS);self.assertEqual(len(value['assets']),1020)
        self.assertFalse(value['new_training']);self.assertFalse(value['benchmark_scores_modified']);self.assertEqual(value['execution_device'],'CPU')
        self.assertEqual(sum(len(g['models'])for g in value['groups'].values()),90)

    def test_all_original_available_predictions_and_references_survive_exactly(self):
        before=self.gallery();after=m.integrate(before);mapped={d['id']:d for d in after['datasets']}
        self.assertEqual(len(after['datasets']),13);self.assertEqual(m.integrate(after),after)
        for old in before['datasets']:
            new=mapped[old['id']]
            if old['id']not in ['BCI','MIST','IHC4BC']:self.assertEqual(old,new);continue
            for a,b in zip(old['fields'],new['fields']):
                self.assertEqual(a['input'],b['input']);self.assertEqual(a['target'],b['target']);self.assertEqual(a['target_id'],b['target_id'])
                known={p['model']:p for p in b['predictions']}
                for prediction in a['predictions']:
                    if prediction.get('available'):self.assertEqual(prediction,known[prediction['model']])

    def test_six_markers_have_explicit_original_dataset_ids_and_selected_model_markers(self):
        after=self.recovered();panels={d['id']:d for d in after['datasets']if d['id']in m.EXTRA_IDS}
        self.assertEqual(set(panels),m.EXTRA_IDS)
        for key,dataset in panels.items():
            base,marker=key.split('_');self.assertEqual(m.validate_recovered_dataset(dataset),base);self.assertEqual(dataset['marker'],marker)
            self.assertEqual(len(dataset['fields']),10);self.assertEqual(len(dataset['models']),10)
            for model in dataset['models']:self.assertEqual(model['run_id'],model['id']+'_'+key)

    def test_new_markers_reject_foreign_dataset_marker_checkpoint_field_and_reference(self):
        for mutate in [lambda d:d.update(source_dataset_id='BCI'),lambda d:d.update(marker='HER2'),lambda d:d['models'][0].update(checkpoint_sha256='0'*64),lambda d:d['models'][0].update(run_id='unet_MIST_HER2'),lambda d:d['fields'][0].update(index=1),lambda d:d['fields'][0]['target'].update(sha256='0'*64),lambda d:d['fields'][0]['predictions'][0].update(input_sha256='0'*64)]:
            after=self.recovered();dataset=next(d for d in after['datasets']if d['id']=='MIST_ER');mutate(dataset)
            with self.assertRaises(ValueError):m.validate_recovered_dataset(dataset)
            with self.assertRaises(ValueError):m.integrate(after)

    def test_original_model_slots_cannot_replace_different_selected_predictions(self):
        after=self.recovered();ds=next(d for d in after['datasets']if d['id']=='BCI')
        model=next(r for r in ds['models']if r['id']=='unet');model['checkpoint_sha256']='0'*64
        with self.assertRaises(ValueError):m.integrate(after)
        after=self.recovered();ds=next(d for d in after['datasets']if d['id']=='BCI');pred=next(p for p in ds['fields'][0]['predictions']if p['model']=='unet');pred['sha256']='0'*64
        with self.assertRaises(ValueError):m.integrate(after)

    def test_a_different_displayed_crop_cannot_receive_an_original_native_prediction(self):
        for name in ['input','target']:
            gallery=self.gallery();dataset=next(d for d in gallery['datasets']if d['id']=='BCI');dataset['fields'][0][name]['sha256']='0'*64
            with self.assertRaises(ValueError):m.integrate(gallery)

    def test_mixed_direction_ER_outputs_stay_blocked_diagnostic_with_explicit_labels(self):
        value=m.load_input();self.assertEqual(value['comparison_prediction_images'],800);self.assertEqual(value['diagnostic_prediction_images'],100)
        panel=next(d for d in self.recovered()['datasets']if d['id']=='MIST_ER')
        self.assertTrue(panel['diagnostic_only']);self.assertFalse(panel['comparison_eligible']);self.assertIn('BLOCKED',panel['notes'])
        self.assertEqual(panel['input_label'],'Archived manifest input (IHC in affected ER rows)')
        self.assertEqual(panel['target_label'],'Archived manifest target (H&E in affected ER rows)')
        for mutate in [lambda d:d.update(diagnostic_only=False),lambda d:d.update(comparison_eligible=True),lambda d:d.update(input_label='Original H&E'),lambda d:d.update(target_label='Chemical ER reference'),lambda d:d.update(notes='')]:
            changed=copy.deepcopy(panel);mutate(changed)
            with self.assertRaises(ValueError):m.validate_recovered_dataset(changed)
        for field in panel['fields']:
            for pred in field['predictions']:self.assertTrue(pred['diagnostic_only']);self.assertFalse(pred['comparison_eligible'])

    def test_recovered_selected_state_binds_exact_original_scored_objects_without_editing_them(self):
        dataset=next(d for d in self.recovered()['datasets']if d['id']=='MIST_ER');model=dataset['models'][0]
        run=json.loads((SITE/'dist/data/runs'/(model['run_id']+'.json')).read_text());before=copy.deepcopy(run)
        rows=m.native_test_evidence(dataset,model,run);self.assertEqual(len(rows),1);self.assertEqual(run,before)
        run['evaluations'][0]['metrics']['lpips']+=1e-8
        with self.assertRaises(ValueError):m.native_test_evidence(dataset,model,run)
        run=before;model=copy.deepcopy(model);model['checkpoint_sha256']='0'*64
        with self.assertRaises(ValueError):m.native_test_evidence(dataset,model,run)

    def test_validator_rejects_missing_marker_profile_and_dropped_panels(self):
        from validate_prediction_gallery import validate_gallery
        index=json.loads((SITE/'dist/data/index.json').read_text())
        gallery=self.recovered();dataset=next(d for d in gallery['datasets']if d['id']=='MIST_ER');dataset.pop('recovery_profile')
        for model in dataset['models']:model.pop('recovery_profile')
        # Put the damaged panel first so this control cannot pass because an unrelated asset is absent.
        gallery['datasets'].remove(dataset);gallery['datasets'].insert(0,dataset)
        with self.assertRaisesRegex(ValueError,'exact reviewed marker profile required'):validate_gallery(gallery,SITE/'dist',index)
        gallery=self.recovered();gallery['datasets']=[d for d in gallery['datasets']if d['id']not in m.EXTRA_IDS]
        with self.assertRaisesRegex(ValueError,'exact reviewed marker panels'):validate_gallery(gallery,SITE/'dist',index)

    def test_fixture_tampering_and_unreviewed_marker_panels_fail_closed(self):
        with tempfile.TemporaryDirectory()as tmp:
            path=Path(tmp)/'modified.json';path.write_text(m.INPUT.read_text()+' ')
            with mock.patch.object(m,'INPUT',path):
                with self.assertRaises(ValueError):m.load_input()
        after=self.recovered();d=copy.deepcopy(next(r for r in after['datasets']if r['id']=='MIST_ER'));d['id']='BCI_ER';d['source_dataset_id']='BCI'
        with self.assertRaises(ValueError):m.validate_recovered_dataset(d)

if __name__=='__main__':unittest.main()
