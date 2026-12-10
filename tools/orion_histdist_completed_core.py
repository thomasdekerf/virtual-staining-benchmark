"""Publish the completed original ORION HistDiST TEST from sealed metadata.

No network, inference, training, or score recomputation occurs here. The original
VAL objects and curves retain their provenance; only a separate full TEST is added.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

RID = 'histdist_reference_job1382601'
CHECKPOINT = '77ecd3e894ed9b6c8470347cd432a117d9b2da43c287691b54154fcb8cd9d3bb'
MANIFEST = '32bb489468f10d4a85d6e1d294bfb24d6fdf46ac1e9cee5d911bad9b708cc298'
RUNNER = 'dca8548ef1ec3f65f76076c50f46cf35f24b9a476f07a9b54f8b1fe56b885c79'
PEER = '4bf42c208e23efa424579f77d80b4abd54971b0d5c1e95280e1e6bae88c14f38'
SUMMARY = '4b30e7c07ce24006106df607d1e364904b034afe1900f174e0f6e136964229ab'
AUDIT_SHA256 = 'f1e971c8ca74be78aa1d82328088904de3f545f2ef95345a23cf6183c8c17fc1'
ROOT = Path('artifacts/evaluation_publication_20261210/histdist')
FIXTURE = Path(__file__).parent / 'immutable_publication_inputs/orion_histdist_test_20261210.json'
FIXTURE_SHA256 = '04023cc177777c6981c3a4a79745d6360c990da79621ff09068d4afed10fe5a0'
COMPARISON_PROTOCOL = 'ORION native256 box11 AlexNet core sums v1'
SOURCES = {
    'histdist.py': '72039a955013682786547ce8575ddc4fcb678267bdb40a104fa3896e00ff0de4',
    'data.py': '0c5b3a63222a0a5a80a4d56117521112f4694ffa79b01ab50b2ec0f5a933c3c5',
    'metrics.py': 'f74def1f5a2c43311fcd170af1f3014ce26b66658e6c4f856c28d9fac5746974',
    'losses.py': '55e73c5234f34a077083dc7c7e0f3aba7da596da6985786ed7be1389dc1ed98f',
    'cache_fp32.py': 'e605816037c3f3e8acab9e3afc57692f3717703ab6391ea71fb26a89d87ba461',
}
METRICS = {'psnr', 'ssim', 'mae', 'delta_e76', 'lpips'}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_packet(packet):
    require(packet['schema'] == 'reviewed_orion_histdist_TEST_publication_v1' and packet['run_id'] == RID,
            'Only the reviewed original HistDiST run is supported')
    require(packet['checkpoint_sha256'] == CHECKPOINT and packet['manifest_sha256'] == MANIFEST and
            packet['runner_sha256'] == RUNNER and packet['source_review_sha256'] == PEER and
            packet['summary_sha256'] == SUMMARY and packet['qualification_audit_sha256'] == AUDIT_SHA256,
            'Selected checkpoint, full TEST or reviewed native execution changed')
    require(packet['full_TEST_count'] == 10952 and packet['selected_step'] == 2000 and packet['terminal_step'] == 10000 and
            packet['native_source_files'] == SOURCES, 'Original source and fixed selection required')
    require(packet['chemical_HE_intensities_as_condition'] is False and packet['no_checkpoint_reselection'] is True and
            packet['no_VAL_rerun'] is True and packet['no_new_training'] is True and packet['optional_metrics_complete'] is False,
            'Do not change conditioning, selection or claim uncomputed optional metrics')
    require(packet['standalone_OS_exit_code_receipt_available'] is False,
            'The original launcher did not separately persist OS exit status')
    require(len(packet['native_pretrained_assets']) == 15 and packet['native_pretrained_revisions'] == {
        'sd15': '451f4fe16113bff5a5d2269ed5ad43b0592e9a14', 'phikon': '057cc0295895c2df3dd7681a89680da6015cbefe'},
        'Original pretrained asset revisions required')
    evaluation = packet['evaluation']
    require((evaluation['dataset'], evaluation['marker'], evaluation['split'], evaluation['n'], evaluation['crop_size']) ==
            ('orion', 'H&E', 'test', 10952, 256) and evaluation['rankable'] is True and evaluation['partial'] is False,
            'Only the complete original held-out TEST may be imported')
    require(evaluation['checkpoint_sha256'] == CHECKPOINT and evaluation['manifest_sha256'] == MANIFEST and
            evaluation['comparison_protocol'] == COMPARISON_PROTOCOL and evaluation['comparison_protocol_review_sha256'] == PEER and
            evaluation['evidence']['sha256'] == SUMMARY, 'TEST checkpoint/cohort or metric identity changed')
    require(set(evaluation['metrics']) == METRICS and all(type(v) in (float, int) and math.isfinite(v)
            for v in evaluation['metrics'].values()) and evaluation['coverage'] == {key: 10952 for key in METRICS},
            'Full finite core5 metrics and tile counts required')
    protocol = 'Box SSIM · 256px · n=10,952'
    expected_id = hashlib.sha256(f'{RID}|orion|test|{protocol}|10952'.encode()).hexdigest()[:12]
    require(evaluation['id'] == expected_id and evaluation['protocol'] == protocol and
            evaluation['as_of'] == packet['completed_utc'] == '2026-12-09T12:04:43.651482+00:00',
            'Completed native TEST identifier or timestamp changed')
    return packet


def verify_private_evidence(workspace, packet):
    """Verify small immutable receipts when available; never read model/array files."""
    base = Path(workspace) / ROOT
    audit_path = base / 'qualification_audit.private.json'
    require(audit_path.is_file() and not audit_path.is_symlink() and sha(audit_path) == AUDIT_SHA256,
            'Native HistDiST qualification audit changed')
    audit = json.loads(audit_path.read_text())
    checks = ('passed', 'all200_native_UNet_calls_per_batch', 'core_means_exactly_match_sums_divided_by_actual_N',
              'all_guarded_native_outputs_and_metrics_finite', 'checkpoint_full_SHA_rechecked_unchanged',
              'all15_original_pretrained_assets_full_SHA_rechecked', 'LPIPS_assets_full_SHA_rechecked',
              'full_prediction_and_shared_target_cache_SHA_rechecked', 'TEST_manifest_full_SHA_rechecked',
              'native_source_files_SHA_rechecked', 'full_log_no_Traceback_or_OOM_or_assertion',
              'matching_terminal_full_completion_log_marker', 'no_new_training_or_inference',
              'no_checkpoint_reselection', 'no_VAL_or_curve_changes')
    require(all(audit[key] is True for key in checks) and audit['n'] == 10952 and audit['missing_rows'] == 0 and
            audit['checkpoint_sha256'] == CHECKPOINT and audit['manifest_sha256'] == MANIFEST and
            audit['metrics'] == packet['evaluation']['metrics'], 'Native execution did not qualify')
    for name, record in audit['files'].items():
        path = base / name
        require(path.resolve().is_relative_to(base.resolve()) and path.is_file() and not path.is_symlink() and
                path.stat().st_size == record['bytes'] and sha(path) == record['sha256'],
                'HistDiST qualification receipt changed: ' + name)
    summary = json.loads((base / 'original_summary.json').read_text())
    progress = json.loads((base / 'original_progress.json').read_text())
    require(summary['complete'] and summary['n'] == progress['processed'] == 10952 and
            summary['metrics'] == packet['evaluation']['metrics'] == {k: progress['sums'][k] / 10952 for k in METRICS} and
            summary['identity'] == progress['identity'] and summary['identity']['runner_sha256'] == RUNNER,
            'The complete summary and original SUM/N progress disagree')


def load_packet(workspace=None):
    require(FIXTURE.is_file() and not FIXTURE.is_symlink() and sha(FIXTURE) == FIXTURE_SHA256,
            'Reviewed portable HistDiST fixture changed')
    packet = validate_packet(json.loads(FIXTURE.read_text()))
    if workspace is not None and (Path(workspace) / ROOT / 'qualification_audit.private.json').exists():
        verify_private_evidence(workspace, packet)
    return packet


def integrate(workspace, runs, source=None):
    """Return partial metadata patches and a separate TEST; never replace old scores."""
    packet = load_packet(workspace)
    require(RID in runs, 'Original ORION HistDiST run is missing')
    run = runs[RID]
    require(run.get('model') == 'histdist' and run.get('datasets') == ['orion'] and run.get('marker') == 'H&E',
            'The selected native TEST belongs to another scientific run')
    require(run.get('checkpoint_sha256') in (None, CHECKPOINT), 'Existing selected-checkpoint lineage differs')
    evaluation = packet['evaluation']
    existing = [e for e in run.get('evaluations', []) if e.get('id') == evaluation['id']]
    require(not existing or existing == [evaluation], 'A previously imported HistDiST TEST differs')
    binding = {'file': 'benchmark-site/tools/immutable_publication_inputs/orion_histdist_test_20261210.json',
               'sha256': FIXTURE_SHA256, 'label': 'Source-reviewed original ORION HistDiST full TEST'}
    sources = copy.deepcopy(run.get('sources', []))
    if binding not in sources:
        sources.append(binding)
    patch = dict(state='Evaluated', training_complete=True, evaluation_complete=True, test_evaluation_complete=True,
                 scheduler_status='Complete', checkpoint_sha256=CHECKPOINT, evaluation_seconds=packet['evaluation_seconds'],
                 training_completion_basis=packet['training_completion_basis'], evaluation_device=packet['inference_device'],
                 status_as_of=packet['completed_utc'], native_TEST_qualification='Original selected checkpoint; complete held-out native core5 evaluation',
                 native_TEST_execution_profile=evaluation['native_execution_profile'], sources=sources)
    require('evaluations' not in patch, 'Metadata patches cannot overwrite scientific objects')
    return dict(run_updates={RID: patch}, evaluations=[dict(run_id=RID, evaluation=copy.deepcopy(evaluation), new_evaluation=not existing)],
                observed_utc=packet['completed_utc'], public_proof=copy.deepcopy(packet))
