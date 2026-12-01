"""Status only for the exact reviewed MIST/IHC4BC native architecture wave."""
import copy
from pathlib import Path
import re
from architecture_catalog import create_run
from breast_campaign_results import require,read,sha,apply_status
from native_breast_status import native_digest

SOURCE='c4d87f20a9813208a618c9220d8db13fab5b63f1ca14f16cf84a17b9071f2a0e'
CAMPAIGN='09374bd2a11abfb931d6f4668b286534b3e211b1834eef135b05444ba2c7147c'
TUPLES={(m,d,k)for m in ['uformer','swinir','i2imamba']for d in ['MIST','IHC4BC']for k in ['HER2','ER','PR','Ki67']}

def reviewed(campaign,review_path,release_path):
    import yaml
    plan=read(campaign);review=read(review_path);release=read(release_path)
    require(review.get('passed')is True and sha(campaign)==review.get('campaign_sha256')==release.get('campaign_sha256')==CAMPAIGN
        and plan.get('source_sha256')==review.get('source_sha256')==release.get('source_sha256')==SOURCE
        and plan.get('controller_sha256')==review.get('controller_sha256')and plan.get('world_size')==4
        and plan.get('clinical_grade_labels_used')is False and plan.get('test_used_for_selection')is False and plan.get('marker_pooling')is False
        and release.get('released_utc'),'Exact source/configuration review and actual architecture release required')
    require(len(plan['tasks'])==len(release['task_job_ids'])==24 and {(t['model'],t['dataset'],t['marker'])for t in plan['tasks']}==TUPLES,'Exact24 independent native model/dataset/stain tuples required')
    jobs=release['task_job_ids']
    require(len(set(jobs))==24 and all(isinstance(j,str)and re.fullmatch(r'[0-9]+_'+str(i),j)for i,j in enumerate(jobs))
        and len({j.split('_')[0]for j in jobs})==1,'Actual24 distinct released array-task identities required')
    result={}
    for i,t in enumerate(plan['tasks']):
        path=campaign.parent/'configs'/Path(t['config']).name;cfg=yaml.safe_load(path.read_text())
        require(t['index']==i and t['per_task_gpus']==4 and t['source_sha256']==SOURCE and t.get('fresh_from_scratch')is True
            and t['public_run_id']==f"breast_native__{t['model']}_{t['dataset']}_{t['marker']}_20261130"
            and sha(path)==t['config_sha256']and native_digest(cfg)==t['scientific_config_sha256']
            and cfg['model']['name']=={'i2imamba':'i2i_mamba'}.get(t['model'],t['model'])
            and cfg['data']['datasets']==[t['dataset']]and cfg['data']['marker']==t['marker']
            and cfg['paired_protocol']['split_counts']==t['full_split_counts']
            and all(cfg['data'].get('max_'+s+'_samples')is None for s in ['train','val','test'])
            and t['native_minimum']['horizon']==80000 and t['native_minimum']['patience']==8,'Reviewed uncapped native architecture cohort changed')
        result[t['public_run_id']]=dict(task=t,job=release['task_job_ids'][i],config=path)
    return result

def admit(policy,rows,review_path,release_path):
    result=copy.deepcopy(policy);result['eligible_run_ids']+=sorted(set(rows)-set(result['eligible_run_ids']))
    result['status_only_run_ids']=sorted(set(result.get('status_only_run_ids',[]))|set(rows))
    result['breast_architecture_status_review']=dict(source_sha256=SOURCE,campaign_sha256=CAMPAIGN,source_review_sha256=sha(review_path),actual_release_receipt_sha256=sha(release_path),status_only_run_ids=sorted(rows))
    return result

def integrate(data,runs,snapshot,queue,rows,published_evaluations=None):
    names={m['id']:m['name']for m in data['models']};targets={t['run_dir']:t for t in snapshot['targets']};result=[]
    for rid,b in rows.items():
        t=b['task'];target=targets.get(t['run_dir'])
        require(target and target['job_id']==b['job']and target['model']==t['model']and target['dataset']==t['dataset']and target['marker']==t['marker'],'Actual architecture queue target differs from reviewed release')
        run=copy.deepcopy(runs.get(rid)or create_run(rid,t['model'],t['dataset'],names,marker=t['marker'],variant='Native published architecture · full reference + fresh patience · seed42',
            configuration=b['config'].read_text(),source_sha256=SOURCE,scientific_config_sha256=t['scientific_config_sha256'],config_sha256=t['config_sha256'],
            crop_size=256,train_tiles=t['full_split_counts']['train'],gate_passed=False,evaluation_complete=False,native_adequacy_verified=False,clinical_score_evaluation=False,
            independent_final_qualification_pending=True,notes='Independent stain-specific native training; source groups do not establish patient-disjoint splits. Actual four-GPU learned/resume proof and full native training/VAL/TEST qualification precede scores.'))
        ranked=[e for e in run['evaluations']if e.get('rankable')]
        require(not ranked or published_evaluations is not None and run.get('native_adequacy_verified')is True and run.get('evaluation_complete')is True and all(published_evaluations.get((rid,e['id']))==e for e in ranked),'Architecture status receipt cannot authorize final scores; it can only preserve entire previously qualified scientific payloads')
        require(run['model']==t['model']and run.get('source_sha256')==SOURCE
            and run.get('scientific_config_sha256')==t['scientific_config_sha256'],'Existing architecture record belongs to another native lineage')
        apply_status(run,target,snapshot,queue,recipe_check=native_digest);result.append(run)
    return result
