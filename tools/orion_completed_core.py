"""Import the independently checked original 17-channel ORION Mamba TEST.

This is a metadata-only adapter. The published fixture is sealed after checking
the private execution receipts; historical validation objects remain untouched.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

RID = 'i2imamba_direct_job1364937'
CHECKPOINT = 'a0678d7eaba54fed67eacddce276283041f1a5423cd0535742b7de6f12fdf3d4'
MANIFEST = '32bb489468f10d4a85d6e1d294bfb24d6fdf46ac1e9cee5d911bad9b708cc298'
ROOT = Path('artifacts/evaluation_only_audit_20261207/orion_mamba')
FIXTURE = Path(__file__).parent / 'immutable_publication_inputs/orion_mamba_test_20261207.json'
FIXTURE_SHA256 = '16eadd2f413555067edcdd938239d2121d365c19f7a1d8cbf57815802c3f7d94'
AUDIT_SHA256 = 'c1d16c15123dd90c497c5ececc720af55fc274edb5b55061bbb22d8623a9159a'
SUMMARY_SHA256 = 'd4551b4829d840d32cd4d576c45180ae610c40b5cdf2e3a92d009ec5c408ee34'
PEER_SHA256 = '728b130504c13e90872b2750e1780a4c6041d348bd14a3a14cdb98e9a23b25dc'
EXIT_SHA256 = 'f00d1ede4176044a71e88c5bb67e23dfae8852a23b040eac1f0aebaed76fde5d'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def private_packet(workspace):
    base = Path(workspace) / ROOT
    audit_path = base / 'completion_audit.private.json'
    require(sha(audit_path) == AUDIT_SHA256, 'ORION completion audit changed')
    audit = json.loads(audit_path.read_text())
    require(audit['passed'] and audit['full_core_metrics_complete']
            and audit['no_training'] and audit['no_checkpoint_reselection'], 'ORION execution did not qualify')
    for name, evidence in audit['files'].items():
        path = base / name
        require(path.resolve().is_relative_to(base.resolve()) and not path.is_symlink()
                and path.stat().st_size == evidence['bytes'] and sha(path) == evidence['sha256'],
                'ORION receipt file changed: ' + name)
    summary_path = base / 'test_last80k_core_v1/summary.json'
    peer_path = base / 'independent_eval_source_review.private.json'
    exit_path = base / 'process_exit_audit.private.json'
    require(sha(summary_path) == SUMMARY_SHA256 and sha(peer_path) == PEER_SHA256
            and sha(exit_path) == EXIT_SHA256, 'ORION reviewed summary or clean-exit proof changed')
    report, peer, exit_proof = [json.loads(p.read_text()) for p in (summary_path, peer_path, exit_path)]
    identity = report['identity']
    require(peer['passed'] and exit_proof['passed'] and exit_proof['checkpoint_unchanged']
            and exit_proof['no_traceback_or_OOM'], 'ORION source or exit check failed')
    require(report['complete'] and report['split'] == 'test' and report['n'] == 10952
            and not identity['pilot_not_production'] and identity['evaluated_count'] == 10952,
            'Only the complete ORION held-out TEST can be published')
    require(identity['checkpoint_sha256'] == peer['checkpoint_sha256'] == CHECKPOINT
            and exit_proof['checkpoint_after_evaluation_sha256'] == CHECKPOINT
            and identity['test_manifest_sha256'] == peer['TEST_manifest_sha256'] == MANIFEST,
            'ORION checkpoint or held-out cohort changed')
    require(identity['channels'] == list(range(17)) and identity['crop'] == 256
            and identity['batch_size'] == 4 and identity['TF32'] is False
            and identity['runner_sha256'] == peer['runner_sha256']
            and identity['source_files'] == peer['frozen_files'], 'ORION source, geometry or precision changed')
    values = report['metrics']
    require(set(values) == {'psnr', 'ssim', 'mae', 'delta_e76', 'lpips'}
            and all(type(v) in (float, int) and math.isfinite(v) for v in values.values())
            and values == audit['metrics'] == exit_proof['complete_final_stdout_marker']['metrics'],
            'ORION completed metric identity changed')
    protocol = 'Box SSIM · 256px · n=10,952'
    eid = hashlib.sha256(f'{RID}|orion|test|{protocol}|10952'.encode()).hexdigest()[:12]
    evidence = {'file': str(ROOT / 'test_last80k_core_v1/summary.json'), 'sha256': SUMMARY_SHA256}
    evaluation = dict(id=eid, dataset='orion', marker='H&E', split='test', n=10952,
        protocol=protocol, metrics=values, rankable=True, partial=False,
        manifest_sha256=MANIFEST, checkpoint_sha256=CHECKPOINT, crop_size=256,
        metric_protocol=report['metric_protocol'],
        comparison_protocol='ORION native256 box11 AlexNet core sums v1',
        comparison_protocol_review_sha256=PEER_SHA256,
        coverage={key: 10952 for key in values}, evidence=evidence,
        selection='Original primary last.pt at 80,000 configured updates; no validation or test reselection',
        position={'global_step': 80000}, as_of=report['completed_utc'],
        metric_scope='Core image and AlexNet LPIPS metrics; optional pathology scores are not claimed.')
    return dict(schema='reviewed_orion_mamba_test_publication_v1', run_id=RID,
        checkpoint_sha256=CHECKPOINT, manifest_sha256=MANIFEST, evaluation=evaluation,
        source_review_sha256=PEER_SHA256, completion_audit_sha256=AUDIT_SHA256,
        clean_exit_audit_sha256=EXIT_SHA256, evaluation_seconds=report['runtime_seconds'],
        completed_utc=report['completed_utc'], inference_device='Ubuntu NVIDIA RTX 4080 SUPER',
        native_source_files=identity['source_files'],
        training_completion_basis='Original configured 80,000-update schedule reached; no new plateau or exact paper-reproduction claim.',
        source_disclosure=report['source_note'])


def load_packet(workspace=None):
    require(sha(FIXTURE) == FIXTURE_SHA256, 'Reviewed public ORION fixture changed')
    packet = json.loads(FIXTURE.read_text())
    if workspace is not None and (Path(workspace) / ROOT / 'completion_audit.private.json').exists():
        require(private_packet(workspace) == packet, 'ORION private evidence and public fixture differ')
    return packet


def integrate(workspace, runs, source=None):
    packet = load_packet(workspace)
    require(RID in runs and runs[RID]['model'] == 'i2imamba'
            and runs[RID]['datasets'] == ['orion'], 'Original ORION Mamba run is missing')
    result = copy.deepcopy(runs[RID])
    evaluation = packet['evaluation']
    existing = [e for e in result['evaluations'] if e['id'] == evaluation['id']]
    require(not existing or existing == [evaluation], 'A previously published ORION test differs')
    if not existing:
        result['evaluations'].append(copy.deepcopy(evaluation))
    result.update(state='Evaluated', training_complete=True, evaluation_complete=True,
        test_evaluation_complete=True, scheduler_status='Complete',
        checkpoint_sha256=CHECKPOINT, evaluation_seconds=packet['evaluation_seconds'],
        training_completion_basis=packet['training_completion_basis'],
        evaluation_device=packet['inference_device'], status_as_of=packet['completed_utc'])
    binding = {'file': 'benchmark-site/tools/immutable_publication_inputs/orion_mamba_test_20261207.json',
               'sha256': FIXTURE_SHA256, 'label': 'Source-reviewed original 17-channel ORION full TEST'}
    if binding not in result['sources']:
        result['sources'].append(binding)
    return dict(run_updates={RID: result}, evaluations=[dict(run_id=RID,
        evaluation=copy.deepcopy(evaluation), new_evaluation=not existing)],
        observed_utc=packet['completed_utc'], public_proof=packet)
