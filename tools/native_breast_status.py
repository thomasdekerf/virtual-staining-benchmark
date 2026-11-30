"""Exact reviewed five-family BCI execution records; no result authorization."""
import copy
import hashlib
import json
from pathlib import Path

from architecture_catalog import create_run
from breast_campaign_results import require,read,sha,apply_status

MODELS={'diffvs','palette','dgr','stainexpert','unistainnet'}
SOURCE='55204e10477d7d6ba0c96f522196afb4a5f0b648c9057636026173f20710480b'
CAMPAIGN='5ee8d1f693592b03d562054ee85bbfb51ff0e091d8571e176c398fa2dbf9a77d'


def native_digest(config):
    value=copy.deepcopy(config);value.pop('_config_path',None);value['train'].pop('max_seconds',None)
    for field in ['paired_protocol','breast_protocol']:value.get(field,{}).pop('status',None)
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def reviewed_native(campaign_path,review_path,submission_path):
    import yaml
    plan=read(campaign_path);review=read(review_path);receipt=read(submission_path)
    require(sha(campaign_path)==review.get('campaign_sha256')==receipt.get('campaign_sha256')==CAMPAIGN
        and review.get('passed')is True and plan.get('source_sha256')==review.get('source_sha256')==receipt.get('source_sha256')==SOURCE
        and plan.get('controller_sha256')==review.get('controller_sha256') and plan.get('world_size')==4 and plan.get('clinical_grade_labels_used')is False and plan.get('test_used_for_selection')is False
        and review.get('world_size')==4 and review.get('full_counts')=={'train':3311,'val':585,'test':977}
        and receipt.get('released_utc'),'Exact independently reviewed and released five-task native campaign required')
    require(len(plan['tasks'])==5 and {t['model']for t in plan['tasks']}==MODELS and len(receipt['task_job_ids'])==5,'Exact native five-family task set required')
    rows={}
    for index,task in enumerate(plan['tasks']):
        config=campaign_path.parent/'configs'/Path(task['config']).name
        require(task['index']==index and task['model']in MODELS and task['dataset']=='BCI'and task['marker']=='HER2'
            and task['source_sha256']==SOURCE and task['per_task_gpus']==4 and task.get('fresh_from_scratch')is True
            and sha(config)==task['config_sha256']and native_digest(yaml.safe_load(config.read_text()))==task['scientific_config_sha256'],'Actual reviewed native BCI recipe changed')
        require(task['public_run_id']==f'bci_native__{task["model"]}_HER2_20261130','Unreviewed public native identity')
        rows[task['public_run_id']]=dict(task=task,job=receipt['task_job_ids'][index],config=config)
    return rows


def integrate(data,runs,snapshot,queue,campaign_path,review_path,submission_path,policy,published_evaluations=None):
    rows=reviewed_native(campaign_path,review_path,submission_path);targets={t['run_dir']:t for t in snapshot['targets']};names={m['id']:m['name']for m in data['models']};result=[]
    for rid,bound in rows.items():
        task=bound['task'];require(rid in policy['eligible_run_ids']and rid in policy.get('status_only_run_ids',[]),'Native execution identity needs explicit status-only publication admission')
        target=targets.get(task['run_dir']);require(target and target['job_id']==bound['job']and target['model']==task['model'],'Current actual native task target/submission differs')
        run=copy.deepcopy(runs.get(rid)or create_run(rid,task['model'],'BCI',names,marker='HER2',variant='BCI native published model · full reference + fresh patience · seed42',
            configuration=bound['config'].read_text(),source_sha256=SOURCE,scientific_config_sha256=task['scientific_config_sha256'],config_sha256=task['config_sha256'],
            crop_size=256,train_tiles=3311,gate_passed=False,clinical_score_evaluation=False,evaluation_complete=False,independent_final_qualification_pending=True,native_adequacy_verified=False,
            notes='Fresh native full-capacity training. Actual four-GPU update/resume and complete reference plus fresh validation patience precede result qualification. No score is inferred from a submission.'))
        ranked=[e for e in run['evaluations']if e.get('rankable')]
        require(not ranked or published_evaluations is not None and all(published_evaluations.get((rid,e['id']))==e for e in ranked),'Native status receipt can only preserve entire already-published scientific payloads')
        apply_status(run,target,snapshot,queue,recipe_check=native_digest);result.append(run)
    return result


def admitted_policy(policy,rows,review_path,submission_path):
    result=copy.deepcopy(policy)
    result['eligible_run_ids']=result['eligible_run_ids']+sorted(set(rows)-set(result['eligible_run_ids']))
    result['status_only_run_ids']=sorted(set(result.get('status_only_run_ids',[]))|set(rows))
    result['native_breast_status_review']={'source_sha256':SOURCE,'campaign_sha256':CAMPAIGN,
        'source_review_sha256':sha(review_path),'actual_release_receipt_sha256':sha(submission_path),'status_only_run_ids':sorted(rows)}
    return result
