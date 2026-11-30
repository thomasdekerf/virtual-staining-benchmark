"""Presentation states from actual scheduler/phase evidence, never reason text."""
import re

ACTIVE = {'RUNNING', 'PENDING', 'CONFIGURING', 'SUSPENDED', 'REQUEUED', 'REQUEUE_FED'}
TERMINAL = {'COMPLETED', 'FAILED', 'CANCELLED', 'TIMEOUT', 'OUT_OF_MEMORY', 'NODE_FAIL', 'PREEMPTED', 'BOOT_FAIL', 'DEADLINE'}


def scheduler_code(value):
    return str(value or '').upper().split('+', 1)[0].split(' ', 1)[0]


def failed_run(run):
    return (scheduler_code(run.get('scheduler_status')) in TERMINAL - {'COMPLETED'}
            or run.get('execution_phase') in {'failed', 'evaluation_failed'}
            or bool(re.match(r'^(failed|interrupted|cancelled|out of memory|timeout|blocked)(?:\b| /)', str(run.get('state', '')).lower())))


def active_run(run):
    if failed_run(run):
        return False
    if 'execution_active' in run:
        return run['execution_active'] is True
    code = scheduler_code(run.get('scheduler_status'))
    if code in ACTIVE:
        return True
    if code in TERMINAL or run.get('training_complete'):
        return False
    return False  # Absence of structured live evidence is not an active job.



def pending_scores(run, dataset):
    if failed_run(run) or any(e.get('rankable') and e.get('dataset') == dataset for e in run.get('evaluations', [])):
        return False
    return active_run(run) or run.get('training_complete') is True or run.get('result_verification_pending') is True


def latest_observation(runs):
    return max((r['status_as_of'] for r in runs if r.get('status_as_of')), default=None)
