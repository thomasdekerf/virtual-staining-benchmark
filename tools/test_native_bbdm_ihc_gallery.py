"""Public-only identity/preservation controls for the native BBDM gallery supplement."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
import native_bbdm_ihc_gallery as m

SITE = Path(__file__).resolve().parents[1]


class NativeBBDMGallery(unittest.TestCase):
    def baseline(self):
        value = m.load_input()
        gallery = json.loads((SITE / 'dist/data/prediction-gallery.json').read_text())
        out = copy.deepcopy(gallery)
        # Public fixture supports either the committed old or already integrated version.
        dataset = next(d for d in out['datasets'] if d['id'] == 'IHC4BC')
        self.assertEqual(len(dataset['fields']), 10)
        return out, value

    def test_exact_input_and_idempotence(self):
        gallery, value = self.baseline()
        before = copy.deepcopy(gallery)
        changed = m.integrate(gallery)
        self.assertEqual(gallery, before)
        self.assertEqual(m.integrate(changed), changed)
        dataset = next(d for d in changed['datasets'] if d['id'] == 'IHC4BC')
        self.assertEqual(next(x for x in dataset['models'] if x['id'] == 'bbdm'), value['model'])
        for field in dataset['fields']:
            old = next(d for d in before['datasets'] if d['id'] == 'IHC4BC')['fields'][field['index']]
            self.assertEqual(field['input'], old['input'])
            self.assertEqual(field['target'], old['target'])
            self.assertEqual([p for p in field['predictions'] if p['model'] != 'bbdm'], [p for p in old['predictions'] if p['model'] != 'bbdm'])
        self.assertEqual([d for d in changed['datasets'] if d['id'] != 'IHC4BC'], [d for d in before['datasets'] if d['id'] != 'IHC4BC'])

    def test_wrong_tissue_field_is_rejected(self):
        gallery, _ = self.baseline()
        dataset = next(d for d in gallery['datasets'] if d['id'] == 'IHC4BC')
        dataset['fields'][0]['target']['pixels_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            m.integrate(gallery)

    def test_other_selected_checkpoint_is_rejected(self):
        gallery, _ = self.baseline()
        dataset = next(d for d in gallery['datasets'] if d['id'] == 'IHC4BC')
        next(x for x in dataset['models'] if x['id'] == 'bbdm')['checkpoint_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            m.integrate(gallery)

    def test_exact_public_assets_and_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            dist = Path(temp)
            source = SITE / 'dist' / m.PREFIX
            self.assertEqual(m.install_assets(dist, source)['native_predictions'], 10)
            self.assertEqual(m.install_assets(dist)['score_changes'], 0)
            (dist / m.PREFIX / '0.png').write_bytes(b'changed')
            with self.assertRaises(ValueError):
                m.install_assets(dist)


if __name__ == '__main__':
    unittest.main()
