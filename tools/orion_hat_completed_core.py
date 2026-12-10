"""Import reviewed full VAL/TEST for four fixed, original ORION HAT runs.

Only metadata patches and eight separately identified evaluations are returned.
The 1,024-tile validation selections and all existing scientific objects remain
unchanged. This adapter does not import models or read checkpoint/cache payloads.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

ROOT = Path('artifacts/orion_full_core_publication_20261210/hat4')
FIXTURE = Path(__file__).parent / 'immutable_publication_inputs/orion_hat_full_20261210.json'
FIXTURE_SHA256 = 'ab5e776665f2931e810f69a5084fb273729361eb98eb79e667df22ddc97e675e'
CAPTURE_SHA256 = 'ee42097bc55216b325e2e21009feac8d4895f9df450966749a30ca0e86dbacd9'
QUALIFIER_SHA256 = 'effa066b7a7349ca6871168545592c8643090a8a8b1cd5789a5ebce0623950db'
FINAL_REVIEW_SHA256 = 'f62c8d90baf6857d6ac7bc08462bd2c1cb86d11a666baeefa2e3b7e9aa8eeeb7'
PROTOCOL = 'ORION native256 box11 AlexNet core sums v1'
RUN_IDS = (
    'hat_l_charbonnier_lpips_long128_job1356114',
    'hat_l_charbonnier_lpips_long256_job1356129',
    'hat_l_l1_long128_job1356114',
    'hat_l_l1_long256_job1356129',
)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_packet(workspace=None):
    require(sha(FIXTURE) == FIXTURE_SHA256, 'Reviewed ORION HAT full-split fixture changed')
    packet = json.loads(FIXTURE.read_text())
    require(packet['schema'] == 'reviewed_orion_HAT4_full_core_publication_v1'
            and set(packet['runs']) == set(RUN_IDS)
            and packet['completion_capture_sha256'] == CAPTURE_SHA256
            and packet['comparison_protocol'] == PROTOCOL,
            'Reviewed ORION HAT publication scope changed')
    if workspace is not None:
        private = Path(workspace) / ROOT
        capture = private / 'completion_capture_20261210T070142Z.private.json'
        if capture.exists():
            review_path = private / 'independent_final_review.private.json'
            require(review_path.exists() and sha(review_path) == FINAL_REVIEW_SHA256,
                    'ORION HAT independent final publication review is missing or changed')
            review = json.loads(review_path.read_text())
            require(review['passed'] is True and review['public_scores_authorized'] is True
                    and review['completion_capture_sha256'] == CAPTURE_SHA256
                    and review['qualifier_sha256'] == QUALIFIER_SHA256
                    and review['public_packet_sha256'] == FIXTURE_SHA256
                    and sha(capture) == CAPTURE_SHA256
                    and sha(private / 'qualify_hat4.py') == QUALIFIER_SHA256,
                    'ORION HAT private qualification and sealed public fixture differ')
    return packet


def integrate(workspace, runs, source=None):
    packet = load_packet(workspace)
    patches, evaluations = {}, []
    binding = dict(file='benchmark-site/tools/immutable_publication_inputs/orion_hat_full_20261210.json',
                   sha256=FIXTURE_SHA256, label='Source-reviewed original ORION HAT full VAL and TEST')
    for rid in RUN_IDS:
        approved = packet['runs'][rid]
        require(rid in runs, 'Original ORION HAT run is missing: ' + rid)
        run = runs[rid]
        require(run['id'] == rid and run['model'] == 'hat' and run['datasets'] == ['orion']
                and run['task'] == 'mif' and run['marker'] == 'H&E'
                and run['crop_size'] == approved['training_crop_size']
                and run.get('checkpoint_sha256', approved['checkpoint_sha256']) == approved['checkpoint_sha256'],
                'Original ORION HAT model, domain, training crop or checkpoint differs: ' + rid)
        current = run.get('evaluations', [])
        for historical in approved['historical_evaluations']:
            found = [e for e in current if e['id'] == historical['id']]
            require(found == [historical], 'Historical ORION HAT selection or monitor changed: ' + rid)
        for evaluation in approved['evaluations']:
            found = [e for e in current if e['id'] == evaluation['id']]
            require(not found or found == [evaluation], 'Previously published ORION HAT full-split result changed: ' + rid)
            evaluations.append(dict(run_id=rid, evaluation=copy.deepcopy(evaluation), new_evaluation=not found))
        sources = copy.deepcopy(run.get('sources', []))
        if binding not in sources:
            sources.append(copy.deepcopy(binding))
        local = copy.deepcopy(run.get('local_evaluation', {}))
        local.update(run_id=rid, stage='full_validation_and_test', status='complete',
            training_crop=approved['training_crop_size'], evaluation_crop=256,
            val=dict(processed=12402, expected=12402), test=dict(processed=10952, expected=10952),
            remaining_estimate_hours=0, checkpoint_sha256=approved['checkpoint_sha256'],
            no_checkpoint_reselection=True, full_core_metrics_complete=True,
            all_optional_literature_metrics_complete=False, completed_utc=approved['completed_utc'])
        patches[rid] = dict(state='Evaluated', training_complete=True, evaluation_complete=True,
            test_evaluation_complete=True, full_core_evaluation_complete=True,
            all_optional_literature_metrics_complete=False, scheduler_status='Complete',
            execution_active=False, execution_phase='complete', execution_failed=False,
            checkpoint_sha256=approved['checkpoint_sha256'],
            selected_step=approved['selected_step'], training_crop_size=approved['training_crop_size'],
            evaluation_crop_size=256, evaluation_seconds=approved['evaluation_seconds'],
            evaluation_timing_scope=packet['evaluation_timing_scope'],
            training_completion_basis=packet['training_completion_basis'],
            evaluation_source_disclosure=packet['source_disclosure'],
            evaluation_device='Ubuntu NVIDIA RTX 4080 SUPER; native FP32',
            status_as_of=approved['completed_utc'], local_evaluation=local, sources=sources)
    return dict(run_updates=patches, evaluations=evaluations,
                observed_utc=packet['observed_utc'], public_proof=packet)
