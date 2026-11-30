"""Explicit recipe-level paper review for the additional breast status cohort."""
import copy
import hashlib
import json
from pathlib import Path

from breast_campaign_results import DATASETS, require, read, sha

REVIEW_SHA='346331c67522c285e835dabb01529b1da038dc5a1ae733a7764d86b708089017'
NAMES={'m2plgan':'M2PL-GAN','pixrestore':'PixRestore','sheafstain':'SheafStain'}
NOTES={
 'm2plgan':'BCI recipe adapted to 256px rather than the author512px crops; native losses remain. The deepest contextual windows become trivial at this size. MIST uses the transferred BCI schedule, and reference epochs are not necessarily full data epochs.',
 'pixrestore':'Released PixRestore-S standard flow stage with four Euler steps and frozen DINOv2-S. The one-step adversarial stage is absent. The benchmark reference is shorter than the paper250,000-update standard stage; sufficiency has not yet been independently qualified.',
 'sheafstain':'SheafStain with supported UNI-v1 features on 256px patches; breast DAB objectives remain. Reflected neighboring context and online features differ from the full-image paper protocol; whole-slide coherence is not demonstrated.',
}


def reviewed_tasks(workspace,path):
    require(sha(path)==REVIEW_SHA,'Independent publication/recipe review bytes differ')
    review=read(path)
    require(review.get('passed')is True and review.get('primary_sources_only')is True and review.get('all_models_blanket_approved')is False,'Individual primary-source recipe eligibility review required')
    tasks={};models={}
    for profile in review['source_profiles']:
        campaign=Path(profile['campaign_path']);require(campaign.resolve().is_relative_to(workspace.resolve()) and sha(campaign)==profile['campaign_sha256'],'Reviewed frozen campaign changed')
        plan=read(campaign);submission_path=campaign.parent.parent/'submission.json';submission=read(submission_path)
        require(submission['campaign_sha256']==profile['campaign_sha256'] and submission['source_sha256']==profile['source_sha256'] and submission.get('released_utc'),'Actual source-bound released submission required')
        for bound in profile['critical_files']:require(sha(bound['path'])==bound['sha256'],'Reviewed native implementation changed')
        for task in plan['tasks']:
            row=review['per_recipe'][task['public_run_id']]
            if task['dataset']not in DATASETS or row.get('published_method_status_eligible')is not True:continue
            require(task['model']in NAMES and row['model']==task['model'] and row['source_sha256']==task['source_sha256']==profile['source_sha256']
                and row['scientific_config_sha256']==task['scientific_config_sha256'] and row['final_metrics_authorized_by_this_review']is False
                and row['require_separate_scientific_final_qualification']is True and row['variant_label'],'Exact eligible source/recipe/disclosure required')
            config=Path(row['frozen_config_path']);require(config.resolve().is_relative_to(workspace.resolve()) and sha(config)==row['frozen_config_sha256']==task['config_sha256'],'Exact publication-reviewed configuration changed')
            job=submission['task_job_ids'][task['id']]
            require(job==str(submission['array_job_id'])+'_'+str(task['index']),'Actual task/submission identity differs')
            tasks[task['public_run_id']]=dict(task=task,review=row,config=config,job=job,campaign=campaign,submission=submission_path)
            model=review['per_model'][task['model']];urls=model['primary_urls']
            models[task['model']]=dict(title=model['paper_title'],url=urls[0],status='paper_verified',publication_type='preprint'if 'preprint'in model['publication_type']else 'peer_reviewed',
                code_url=next(url for url in urls if url.startswith('https://github.com/')),provenance_urls=urls,
                variant_disclosures=model['mandatory_disclosures'])
    require(len(tasks)==30 and set(models)==set(NAMES),'This review authorizes exactly30breast statuses across3published families')
    return review,tasks,models


def supplemented_policy(policy,tasks,models):
    result=copy.deepcopy(policy)
    for model,paper in models.items():
        if model in result['models']:require(result['models'][model]==paper,'Existing paper citation cannot be replaced')
        result['models'][model]=paper
    result['eligible_run_ids']=result['eligible_run_ids']+sorted(set(tasks)-set(result['eligible_run_ids']))
    result['supplemental_model_ids']=sorted(set(result.get('supplemental_model_ids',[]))|set(models))
    result['supplemental_recipe_review_sha256']=REVIEW_SHA
    result['status_only_run_ids']=sorted(set(result.get('status_only_run_ids',[]))|set(tasks))
    return result


def integrate(data,runs,snapshot,queue,workspace,review_path,policy):
    from architecture_catalog import create_run
    from breast_campaign_results import apply_status
    review,tasks,models=reviewed_tasks(workspace,review_path)
    require(set(tasks)<=set(policy['eligible_run_ids']) and all(policy['models'].get(m)==p for m,p in models.items()),'Curated publication-policy supplement must be explicitly installed before export')
    targets={t['id']:t for t in snapshot['targets']};current_models={m['id']for m in data['models']};added=[]
    for model,paper in models.items():
        if model not in current_models:
            data['models'].append(dict(id=model,name=NAMES[model],priority=None,task='H&E to IHC',family='Published image-to-image translation adaptation',
                backbone=NAMES[model],paper=paper,url=paper['code_url'],notes=NOTES[model],runs=0,evaluated_runs=0,datasets=[]))
    for rid,bound in tasks.items():
        task=bound['task'];target=targets[task['id']]
        require(target['job_id']==bound['job'] and target['run_dir']==task['run_dir'] and target['model']==task['model'],'Actual status target differs from reviewed submitted recipe')
        dataset=DATASETS[task['dataset']]
        run=copy.deepcopy(runs.get(rid)or create_run(rid,task['model'],dataset,NAMES,marker=task['marker'],variant=bound['review']['variant_label'],
            configuration=bound['config'].read_text(),source_sha256=task['source_sha256'],scientific_config_sha256=task['scientific_config_sha256'],
            config_sha256=task['config_sha256'],crop_size=256,train_tiles=task['expected_counts']['train'],gate_passed=False,clinical_score_evaluation=False,
            evaluation_complete=False,registered_only=True,publication_recipe_review_sha256=REVIEW_SHA,
            published_method_adaptation=True,strict_author_reproduction=False,independent_final_qualification_pending=True,native_adequacy_verified=False,
            notes=NOTES[task['model']]))
        require(run['model']==task['model'] and run.get('source_sha256')==task['source_sha256'],'Existing cohort lineage differs')
        require(not any(e.get('rankable')for e in run['evaluations']),'Status-only publication review cannot authorize new ranked metrics')
        apply_status(run,target,snapshot,queue)
        if run['training_complete']and not run['execution_active']:run['state']='Training stopped / native adequacy review pending'
        run['registered_only']=not bool(run.get('last_step'))
        run['variant']=bound['review']['variant_label'];added.append(run)
    return added
