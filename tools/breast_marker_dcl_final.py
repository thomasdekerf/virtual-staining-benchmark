"""One independently qualified DCL MIST/ER result; no other score authority.

The immutable public input is generated after the original source, native gate,
full scalar caches and actual Ubuntu checkpoint inspection are independently
reviewed. It makes later refreshes independent of private checkpoint/source data.
"""
import copy
import hashlib
import json
from pathlib import Path

RID='breast_marker_native__dclgan_MIST_ER_20261203'
RUN_IDS={RID}
SOURCE='7787aa239153d5234363f0af1537ea6bfb8646222f799e57b2ed34025526cb58'
SCIENTIFIC_CONFIG='e1cdd1b9a176aa7c1215d5d78036671d6d6c6c3ae6615d062fcc6db713dfc887'
SELECTED='984131999e3ecdf91e5bcdfbe1f304dee870a9ebb9caf22888550e6bb0ddab84'
QUALIFIER='artifacts/breast_eval_ready_20261207/qualify_dcl_er_final.py'
QUALIFIER_SHA='162903eb8607677c09775c9949b954e59a002d97fea54606f68410c369b5af38'
DEFAULT_REVIEW='artifacts/breast_eval_ready_20261207/DCL_independent_final_review.json'
REVIEW_SHA='51ad6e19e337970aea5d6d40bd54456b665273965b5dd764f4da1a49d9785f7c'
INPUT=Path(__file__).resolve().parent/'immutable_publication_inputs/dcl_mist_er_final.json'
INPUT_SHA='0a848344144367d6001c173e2d67da41c13bfb2ab87f0bc7a4f2c749f7381db8'


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def require(value,message):
    if not value:raise ValueError(message)


def load_input():
    if INPUT_SHA is None or REVIEW_SHA is None:
        raise ValueError('DCL final publication input has not been independently sealed')
    require(INPUT.is_file()and not INPUT.is_symlink()and sha(INPUT)==INPUT_SHA,'Exact independently reviewed DCL publication input required')
    value=json.loads(INPUT.read_text())
    require(value.get('schema')=='reviewed_DCL_MIST_ER_publication_input_v1'and value.get('public_scores_authorized')is True,'Independent DCL public score authorization required')
    require(value.get('run_id')==RID and value.get('source_sha256')==SOURCE and value.get('scientific_config_sha256')==SCIENTIFIC_CONFIG and value.get('checkpoint_sha256')==SELECTED,'Exact DCL model/source/recipe/selected-checkpoint binding required')
    require(value.get('qualifier_sha256')==QUALIFIER_SHA and value.get('independent_review_sha256')==REVIEW_SHA,'Exact independent native qualification must bind the publication input')
    evaluations=value['evaluations']
    require(len(evaluations)==2 and {e['split']for e in evaluations}=={'val','test'}and len({e['id']for e in evaluations})==2,'Exactly two distinct full DCL split evaluations required')
    for row in evaluations:
        require(row['dataset']=='MIST'and row['marker']=='ER'and row['n']=={'val':785,'test':1100}[row['split']]and row['checkpoint_sha256']==SELECTED and row['training_source_sha256']==SOURCE and row['evaluation_source_sha256']==SOURCE and row['rankable']is True and row['partial']is False,'Only exact reviewed full MIST/ER selected metrics may be admitted')
    return value


def _validate_private_review(workspace,value,review_path=None):
    """Replay original text evidence when available; the public fixture remains portable."""
    workspace=Path(workspace);review_path=Path(review_path or DEFAULT_REVIEW)
    if not review_path.is_absolute():review_path=workspace/review_path
    if not review_path.exists():
        require(review_path==workspace/DEFAULT_REVIEW,'An explicitly requested DCL review is missing')
        return
    qualifier=workspace/QUALIFIER
    require(not review_path.is_symlink()and sha(review_path)==REVIEW_SHA and qualifier.is_file()and not qualifier.is_symlink()and sha(qualifier)==QUALIFIER_SHA,'Exact independent DCL qualifier/review required')
    namespace={'__name__':'reviewed_DCL_final','__file__':str(qualifier)}
    exec(compile(qualifier.read_bytes(),str(qualifier),'exec'),namespace)
    review=json.loads(review_path.read_text());result=namespace['reviewed_results'](review,workspace)
    require(set(result)==RUN_IDS and namespace['evaluation_objects'](result[RID],review)==value['evaluations'],'Private full proof and pinned public scientific objects differ')


def reviewed_input(workspace,review_path=None):
    value=load_input();_validate_private_review(workspace,value,review_path);return value


def _run_identity(run):
    require(run.get('id')==RID and run.get('model')=='dclgan'and run.get('datasets')==['MIST']and run.get('marker')=='ER'and run.get('task')=='ihc','Only existing exact DCL MIST/ER identity may receive these scores')
    require(run.get('source_sha256')==SOURCE and run.get('scientific_config_sha256')==SCIENTIFIC_CONFIG,'Existing DCL scientific source/recipe must match')


def integrate_run(run,workspace,review_path=None):
    if run.get('id')!=RID:return run
    value=reviewed_input(workspace,review_path);_run_identity(run)
    require(not run.get('evaluations')or run['evaluations']==value['evaluations'],'Entire previously published DCL evaluation objects must remain unchanged')
    out=copy.deepcopy(run);out.update(copy.deepcopy(value['qualified_fields']));out['evaluations']=copy.deepcopy(value['evaluations'])
    for evidence in value['sources']:
        if evidence not in out.setdefault('sources',[]):out['sources'].append(copy.deepcopy(evidence))
    return out


def integrate(data,workspace,review_path=None):
    """Update one existing row in-place; root owns central refresh orchestration."""
    rows=[run for run in data['runs']if run['id']==RID]
    require(len(rows)==1,'Exactly one existing DCL publication target must be registered')
    before=len(rows[0].get('evaluations',[]))
    data['runs']=[integrate_run(run,workspace,review_path)for run in data['runs']]
    return dict(qualified_run_ids=[RID],scientific_evaluations_added=2-before,existing_scientific_objects_preserved=True)


def status_view(known,workspace,review_path=None):
    """Give the status-only producer a copy; restore the same whole objects later."""
    out=copy.deepcopy(known)
    if RID not in out:return out
    value=reviewed_input(workspace,review_path);_run_identity(out[RID])
    if out[RID].get('evaluations'):
        require(out[RID]['evaluations']==value['evaluations'],'Status refresh must preserve entire independently qualified DCL scientific objects')
        out[RID]['evaluations']=[]
    return out


def admit_policy(policy,workspace,review_path=None):
    reviewed_input(workspace,review_path)
    require(RID in policy['eligible_run_ids'],'Only the already eligible exact DCL target may leave status-only')
    out=copy.deepcopy(policy);out['status_only_run_ids']=[rid for rid in out.get('status_only_run_ids',[])if rid!=RID]
    out['breast_marker_qualified_run_ids']=sorted(set(out.get('breast_marker_qualified_run_ids',[]))|RUN_IDS)
    return out
