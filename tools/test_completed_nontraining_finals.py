"""Portable fixture authorization and preservation tests; no private datasets."""
import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import completed_nontraining_finals as m


class CompletedFinals(unittest.TestCase):
    def rows(self):
        value = m.load_input()
        result = {}
        for rid, row in value['results'].items():
            result[rid] = dict(id=rid, model=row['model'], datasets=[row['dataset']],
                task='unstained' if rid == m.FIN_ID else 'he_to_mif',
                marker='H&E' if rid == m.FIN_ID else 'DAPI / CD3 / panCK',
                source_sha256=row['source_sha256'], parent_run='balance__bbdm_finland_HE' if rid == m.FIN_ID else None,
                scientific_config_sha256=m.HEMIT_CONFIGS.get(rid),
                evaluations=[], gallery=[{'existing': 'private-free image'}], distributions={'existing': 1},
                sources=[{'file': 'old', 'sha256': 'a' * 64}], unrelated_field={'keep': True})
        return result

    def apply(self, runs, result):
        out = copy.deepcopy(runs)
        for rid, update in result['run_updates'].items(): out[rid].update(copy.deepcopy(update))
        for row in result['evaluations']:
            run = out[row['run_id']]
            if not any(e['id'] == row['evaluation']['id'] for e in run['evaluations']):
                run['evaluations'].append(copy.deepcopy(row['evaluation']))
        return out

    def test_exact_authorized_fixture_loads_without_private_runtime(self):
        with TemporaryDirectory() as d:
            value = m.reviewed_input(d)
            self.assertEqual(set(value['results']), m.IDS)
            self.assertEqual(sum(len(r['evaluations']) for r in value['results'].values()), 6)

    def test_changed_or_symlink_fixture_fails_closed(self):
        with TemporaryDirectory() as d:
            path = Path(d) / 'fixture.json'; path.write_text('{}')
            with patch.object(m, 'INPUT', path), self.assertRaises(ValueError): m.load_input()
            alias = Path(d) / 'alias.json'; alias.symlink_to(m.INPUT)
            with patch.object(m, 'INPUT', alias), self.assertRaises(ValueError): m.load_input()

    def test_final_import_is_additive_idempotent_and_preserves_unrelated_payloads(self):
        with TemporaryDirectory() as d:
            runs = self.rows(); original = copy.deepcopy(runs)
            runs['foreign'] = {'id': 'foreign', 'evaluations': [{'old': 'whole object'}]}
            result = m.integrate(d, runs); out = self.apply(runs, result)
            self.assertEqual(runs[m.FIN_ID], original[m.FIN_ID])
            self.assertEqual(sum(row['new_evaluation'] for row in result['evaluations']), 6)
            for rid in m.IDS:
                self.assertEqual(out[rid]['gallery'], runs[rid]['gallery'])
                self.assertEqual(out[rid]['distributions'], runs[rid]['distributions'])
                self.assertEqual(out[rid]['unrelated_field'], runs[rid]['unrelated_field'])
                self.assertTrue(m.validate_public_final(out[rid], result['policy']))
            repeat = m.integrate(d, out)
            self.assertEqual(self.apply(out, repeat), out)
            self.assertEqual(sum(row['new_evaluation'] for row in repeat['evaluations']), 0)
            self.assertEqual(out['foreign'], runs['foreign'])

    def test_wrong_existing_owner_and_changed_entire_evaluation_are_rejected(self):
        with TemporaryDirectory() as d:
            for mutate in [lambda r: r.update(model='pix2pix'), lambda r: r.update(parent_run='foreign')]:
                runs = self.rows(); mutate(runs[m.FIN_ID])
                with self.assertRaises(ValueError): m.integrate(d, runs)
            runs = self.apply(self.rows(), m.integrate(d, self.rows()))
            runs[m.FIN_ID]['evaluations'][0]['evidence']['sha256'] = '0' * 64
            with self.assertRaises(ValueError): m.integrate(d, runs)
            runs = self.rows(); runs[sorted(m.HEMIT_IDS)[0]]['scientific_config_sha256'] = '0' * 64
            with self.assertRaises(ValueError): m.integrate(d, runs)

    def test_status_bypass_requires_whole_exact_qualified_object(self):
        with TemporaryDirectory() as d:
            runs = self.apply(self.rows(), m.integrate(d, self.rows()))
            for key, value in [('checkpoint_sha256', '0' * 64), ('training_complete', False),
                               ('last_step', 100000), ('completed_nontraining_final_review_sha256', '0' * 64)]:
                row = copy.deepcopy(runs[m.FIN_ID]); row[key] = value
                with self.subTest(key=key), self.assertRaises(ValueError): m.validate_public_final(row)
            with self.assertRaises(ValueError): m.validate_public_final({'id': 'foreign', 'training_complete': True})

    def test_actual_protocols_keep_legacy_qualification_and_sparse_panel_counts(self):
        value = m.load_input(); row = value['results'][m.FIN_ID]
        self.assertFalse(row['updates']['native_adequacy_verified'])
        self.assertTrue(row['updates']['configured_horizon_and_patience_verified'])
        self.assertFalse(row['updates']['compute_complete'])
        for e in row['evaluations']:
            self.assertEqual(e['coverage']['dists'], e['n'])
            self.assertEqual(e['coverage']['delta_e2000'], 512)
            self.assertEqual(len(e['nuclei_protocol']), 4)
        self.assertEqual(row['updates']['parent_checkpoint_sha256'], 'aa5ea99b42a39f1b748b2f0929ec57cd508431e0be9c8c3199cc44b20e92c404')

    def test_policy_changes_only_existing_qualified_three(self):
        with TemporaryDirectory() as d:
            qualification = m.integrate(d, self.rows())
            policy = dict(eligible_run_ids=sorted(m.IDS) + ['old'], status_only_run_ids=sorted(m.IDS) + ['old'],
                          excluded_runs={'held': 'quality review'}, models=['unchanged'])
            old = copy.deepcopy(policy); out = m.admitted_policy(policy, qualification)
            self.assertEqual(policy, old); self.assertEqual(out['status_only_run_ids'], ['old'])
            self.assertEqual(out['excluded_runs'], old['excluded_runs'])
            policy['eligible_run_ids'].remove(m.FIN_ID)
            with self.assertRaises(ValueError): m.admitted_policy(policy, qualification)


if __name__ == '__main__': unittest.main()
