"""Exact reviewed source7787 ImplicitStainer finals, separate from status."""
import hashlib
import importlib.util
import json
from pathlib import Path

SOURCE='7787aa239153d5234363f0af1537ea6bfb8646222f799e57b2ed34025526cb58'
PACKAGE='artifacts/breast_expansion_20261203/dec4_qualification'
QUALIFIER_SHA='e74603a8064c3c7914d61b8780462655f30a39bffb122ae90b5ff46324cb6699'
REVIEW_SHA='8dbcd195d699fd24f60a4cca5e3338783296ceff6a6462df8042a60c9b3c714b'
RUN_IDS={f'breast_marker_native__implicitstainer_{dataset}_{marker}_20261203'
    for dataset in ['MIST','IHC4BC']for marker in ['ER','PR','Ki67']}


def load_reviewed(workspace,review_path):
    workspace=Path(workspace);review_path=Path(review_path);path=workspace/PACKAGE/'qualify_implicit6.py'
    for file,digest in [(path,QUALIFIER_SHA),(review_path,REVIEW_SHA)]:
        if file.is_symlink()or not file.is_file()or hashlib.sha256(file.read_bytes()).hexdigest()!=digest:
            raise ValueError('Exact independently reviewed source7787 ImplicitStainer qualification required')
    review=json.loads(review_path.read_text())
    if review.get('passed')is not True or review.get('source_sha256')!=SOURCE:
        raise ValueError('Only the reviewed source7787 native finals are authorized')
    spec=importlib.util.spec_from_file_location('reviewed_breast_marker_implicit6',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    results=module.reviewed_results(review,workspace)
    if set(results)!=RUN_IDS:raise ValueError('Only the six exact ImplicitStainer marker finals may be admitted')
    return module,review,results


def final_campaign_summary(summary,runs,qualified_ids):
    """Project only separately qualified full results into the campaign card."""
    by_id={r['id']:r for r in runs}
    if qualified_ids-set(by_id):raise ValueError('Qualified final run missing from current released targets')
    for row in summary['rows']:
        if row.get('run_id')in qualified_ids:
            run=by_id[row['run_id']]
            if not all(run.get(k)is True for k in ['native_adequacy_verified','training_complete','evaluation_complete']):
                raise ValueError('Full scientific qualification required before a target is evaluated')
            row.update(status='evaluated',reason='Selected checkpoint independently qualified on the complete validation and test splits.')
    states=['queued','training','failed','awaiting_review','prepared','quality_hold','evaluated']
    summary['counts']={state:sum(r['status']==state for r in summary['rows'])for state in states}
    summary['full_evaluated_targets']=len(qualified_ids)
    summary['unfinished_requested_training_gpus']=4*sum(r['scheduler_status']in {'RUNNING','PENDING'}and not r['training_complete']for r in runs)
    return summary


def verify_scientific_preservation(before,after,qualified_runs):
    """All prior whole objects survive; new objects require the strict hook."""
    def objects(runs):
        rows=[((r['id'],e['id']),e)for r in runs for e in r['evaluations']]
        if len(dict(rows))!=len(rows):raise ValueError('Duplicate scientific evaluation identity')
        return dict(rows)
    old=objects(before);published=objects(after);allowed=objects(qualified_runs)
    if any(published.get(key)!=value for key,value in old.items()):raise ValueError('Previously published scientific evaluation changed')
    expected=dict(old)
    for key,value in allowed.items():
        if key in expected and expected[key]!=value:raise ValueError('Requalified scientific evaluation changed')
        expected[key]=value
    if published!=expected:raise ValueError('Only exact separately qualified final objects may be added')
    return len(published)-len(old)
