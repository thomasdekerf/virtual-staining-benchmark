"""Original diffusion completion boundaries; synthetic metadata, no site writes."""
import copy
import unittest

from hemit_original_final import replay_original, original_evaluations
from hemit_dataset_results import CHANNELS, COUNTS


class OriginalFinalTests(unittest.TestCase):
    def cfg(self, model):
        return dict(train=dict(until_plateau=True, max_steps=100000 if model == 'bbdm' else 80000,
                validate_every=2000, schedule='constant', lr=.0001),
            data={}, ema=dict(enabled=True, decay=.999),
            validation=dict(unpadded=True, early_stopping=dict(patience=15 if model == 'bbdm' else 8, min_delta=0.)))

    def minimum(self, model):
        return (dict(kind='updates', horizon=100000, guard_field='warmup_steps', guard=100001, patience=15) if model == 'bbdm' else
            dict(kind='updates', horizon=80000, guard_field='warmup_checks', guard=40, patience=8))

    def rows(self, end, best_at, with_n):
        return [dict(step=s, validation=dict(lpips=.2 if s == best_at else .3,
            **({'samples': 630} if with_n else {}))) for s in range(2000, end + 1, 2000)]

    def status(self, step):
        return dict(step=step, complete=True, early_stop=True, budget_pause=False)

    def test_already_adequate_bbdm_parent_needs_no_invented_child_updates(self):
        proof = replay_original(self.cfg('bbdm'), 'bbdm', self.rows(242000, 212000, False),
            self.status(242000), self.minimum('bbdm'))
        self.assertTrue(proof['independently_replayed_native_adequacy'])
        self.assertEqual(proof['fresh_bad_checks_after_horizon'], 15)
        self.assertEqual(proof['full_validation_checks'], 121)

    def test_i2sb_full_native_horizon_then_fresh_eight(self):
        proof = replay_original(self.cfg('i2sb'), 'i2sb', self.rows(100000, 84000, True),
            self.status(100000), self.minimum('i2sb'))
        self.assertEqual(proof['fresh_bad_checks_after_horizon'], 8)
        with self.assertRaises(ValueError):
            replay_original(self.cfg('i2sb'), 'i2sb', self.rows(98000, 84000, True),
                self.status(98000), self.minimum('i2sb'))

    def test_budget_hardcap_or_truncated_history_rejected(self):
        for damage in ('budget', 'hard_cap', 'gap', 'partial', 'latest_improved'):
            with self.subTest(damage=damage):
                status = self.status(242000); rows = self.rows(242000, 212000, False)
                if damage == 'budget': status['budget_pause'] = True
                if damage == 'hard_cap': status['early_stop'] = False
                if damage == 'gap': rows.pop(5)
                if damage == 'partial': rows[-1]['validation']['samples'] = 9
                if damage == 'latest_improved': rows[-1]['validation']['lpips'] = .1
                with self.assertRaises(ValueError):
                    replay_original(self.cfg('bbdm'), 'bbdm', rows, status, self.minimum('bbdm'))

    def test_shorter_horizon_or_lr_ema_change_rejected(self):
        for damage in ('horizon', 'lr', 'ema'):
            cfg = self.cfg('bbdm'); minimum = self.minimum('bbdm')
            if damage == 'horizon': minimum['horizon'] = 20000
            if damage == 'lr': cfg['train']['lr'] = .001
            if damage == 'ema': cfg['ema']['decay'] = .9
            with self.assertRaises(ValueError):
                replay_original(cfg, 'bbdm', self.rows(242000, 212000, False), self.status(242000), minimum)

    def test_original_final_scores_retain_conditional_pcc_and_full_cohort(self):
        task = dict(model='bbdm', run_dir='/native/parent/bbdm')
        protocol = dict(manifest_sha256=dict(val='a' * 64, test='b' * 64), metric_protocol='UNIT METADATA ONLY')
        cfg = dict(paired_protocol=protocol)
        splits = {}
        for split in ('val', 'test'):
            n = COUNTS[split]; metrics = dict(psnr=30., ssim=.8, mae=.02, lpips=.2); channels = {}
            for c in CHANNELS:
                channels[c] = dict(mae=.02, psnr=30., ssim=.8, pcc_mean_defined_tiles=.4, pcc_defined_tiles=n-1, pcc_total_tiles=n)
                metrics['pcc_sum_per_tile_' + c] = .4 * (n - 1) / n
                metrics['pcc_valid_fraction_' + c] = (n - 1) / n
            splits[split] = dict(n=n, manifest_sha256=protocol['manifest_sha256'][split],
                per_dataset={'HEMIT': dict(n=n, metrics=metrics, fluorescence_channels=channels)})
        from hemit_original_final import BASE_SOURCE
        report = dict(source_sha256=BASE_SOURCE, protocol=protocol, clinical_score_evaluation=False,
            metric_protocol='UNIT METADATA ONLY', full_split_counts=dict(val=630, test=945), full_splits=splits,
            checkpoint_sha256='c' * 64, checkpoint='/native/parent/bbdm/best.pt')
        rows = original_evaluations(report, cfg, task, 'UNIT', dict(file='UNIT', sha256='d' * 64))
        self.assertEqual(rows[1]['metrics']['mif_DAPI_pcc'], .4)
        self.assertEqual(rows[1]['coverage']['mif_DAPI_pcc'], 944)
        report['full_splits']['test']['n'] = 944
        with self.assertRaises(ValueError): original_evaluations(report, cfg, task, 'UNIT', dict(file='UNIT', sha256='d' * 64))


if __name__ == '__main__':
    unittest.main()
