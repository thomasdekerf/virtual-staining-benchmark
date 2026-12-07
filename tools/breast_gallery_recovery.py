"""Reviewed original-checkpoint qualitative breast images; no score authority."""
import copy
import hashlib
import json
from pathlib import Path
import shutil

INPUT=Path(__file__).resolve().parent/'immutable_publication_inputs/breast_gallery_recovery.json'
INPUT_SHA='09914d958cefe04c75bce965c11893fc2793c445caafaadd2e32201d5c9860b2'
PROFILE='archived_breast_native_cpu_gallery_20261207_v2'
MANIFEST='65e412bfc1f5fd841964ef44d09074ab373f66ac22647d7604f360f1479a6b07'
ARCHIVE='af39f2b0938643559aac50e088ceb9658209ddf8930c55ce9e6cc61b273a5518'
PREFIX='images/gallery_breast_recovered_20261207/'
METHODS={'unet','pix2pix','pyramid','asp','pspstain','cut','cyclegan','nafnet','restormer','cssp2p'}
EXTRA_IDS={ds+'_'+marker for ds in ['MIST','IHC4BC']for marker in ['ER','PR','Ki67']}
GROUPS={'BCI_HER2','MIST_HER2','IHC4BC_HER2'}|EXTRA_IDS


def require(value,message):
    if not value:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def load_input():
    require(INPUT.is_file()and not INPUT.is_symlink()and sha(INPUT)==INPUT_SHA,'Exact reviewed original-checkpoint breast gallery fixture required')
    value=json.loads(INPUT.read_text())
    require(value['schema']=='reviewed_archived_breast_native_CPU_gallery_v2'and value['recovery_profile']==PROFILE and value['archive_manifest_sha256']==ARCHIVE and value['manifest_sha256']==MANIFEST,'Original selected checkpoint/source/TEST archive required')
    require(value['execution_device']=='CPU'and value['torch_threads_per_model']==2 and value['concurrent_models']==1 and value['new_training']is False and value['benchmark_scores_modified']is False,'Qualitative native CPU profile required')
    require(set(value['groups'])==GROUPS and len(value['assets'])==1020,'Exact nine breast groups/900 predictions/120 new reference assets required')
    require(value['comparison_prediction_images']==800 and value['diagnostic_prediction_images']==100 and value['diagnostic_group_ids']==['MIST_ER']and value['semantic_direction_audit_sha256']=='dc38d286aa23649176415347a17cb2226f26a4b1b1ee58fcd6c1848a715f5c52','Mixed-direction ER outputs must remain explicitly blocked diagnostic evidence')
    for key,group in value['groups'].items():
        ds,marker=group['source_dataset_id'],group['marker']
        require(group['diagnostic_only']==(key=='MIST_ER')and group['comparison_eligible']==(key!='MIST_ER'),'The affected ER panel must never become an eligible comparison')
        require(key==ds+'_'+marker and group['manifest_sha256']==MANIFEST and set(group['fields'])=={str(i)for i in range(10)}and set(group['models'])==METHODS,'Explicit original dataset/marker/fixed field/model scope required')
        require(group['existing_dataset']==(marker=='HER2')and group['dataset_id']==(ds if marker=='HER2'else key),'Do not pool markers or relabel source datasets')
        for model,row in group['models'].items():
            evidence=row['native_inference_evidence']
            require(evidence['execution_device']=='CPU'and evidence['native_state_strict_load']and evidence['native_inference_state_finite']and evidence['actual_geometry_and_tensor_identities_exact']and evidence['native_CPU_only_no_cross_device_bitwise_claim'],'Actual native selected state/input/CPU proof required')
            if group['existing_dataset']:
                require(set(row['predictions'])==set(group['fields'])and row['model']['run_id']==model+'_'+key and row['model']['checkpoint_sha256']==evidence['selected_checkpoint_sha256'],'Original existing selected model slot required')
        if not group['existing_dataset']:
            dataset=group['new_dataset']
            require(dataset['id']==key and dataset['source_dataset_id']==ds and dataset['marker']==marker and dataset['recovery_profile']==PROFILE and len(dataset['fields'])==10 and len(dataset['models'])==10,'Exact separately labeled marker panel required')
            if key=='MIST_ER':
                require(dataset['diagnostic_only']is True and dataset['comparison_eligible']is False and dataset['input_label']=='Archived manifest input (IHC in affected ER rows)'and dataset['target_label']=='Archived manifest target (H&E in affected ER rows)'and dataset['notes'].startswith('BLOCKED'),'Affected mixed-direction ER must remain labeled diagnostic only')
    for relative,record in value['assets'].items():
        require(not Path(relative).is_absolute()and '..'not in Path(relative).parts and record['bytes']>0 and len(record['sha256'])==64,'Safe exact native display asset required')
    return value


def verify_existing_fields(dataset,group):
    require(dataset['id']==group['source_dataset_id']and dataset['marker']==group['marker']and dataset['manifest_sha256']==MANIFEST and dataset['n']==group['n'],'Original displayed breast cohort required')
    require([f['index']for f in dataset['fields']]==list(range(10)),'Exactly the original ten ordered fields required')
    for field in dataset['fields']:
        row=group['fields'][field['id']]
        require(field['index']==row['index']and field['input']['sha256']==row['input_sha256']and field['target']['sha256']==row['target_sha256']and digest(field['input'])==row['input_record_sha256']and digest(field['target'])==row['target_record_sha256']and hashlib.sha256(str(field.get('source_id','')).encode()).hexdigest()==row['source_id_sha256']and hashlib.sha256(field['target_id'].encode()).hexdigest()==row['target_id_sha256'],'Native prediction must retain the exact original displayed input/reference field')


def integrate(gallery):
    """Copy the gallery, fill30 missing model slots and add six marker panels."""
    value=load_input();out=copy.deepcopy(gallery)
    for group in value['groups'].values():
        matches=[d for d in out['datasets']if d['id']==group['dataset_id']]
        if not group['existing_dataset']:
            require(len(matches)<=1,'Duplicate marker gallery panel')
            if matches:require(matches[0]==group['new_dataset'],'An existing marker panel differs from the reviewed native export')
            else:out['datasets'].append(copy.deepcopy(group['new_dataset']))
            continue
        require(len(matches)==1,'Original breast gallery dataset required');dataset=matches[0];verify_existing_fields(dataset,group)
        models={m['id']:m for m in dataset['models']}
        for family,row in group['models'].items():
            current=models.get(family)
            require(current is not None and(current==row['model']or digest(current)==row['expected_before_sha256']),'Do not replace a different selected model or an available gallery slot')
            current.clear();current.update(copy.deepcopy(row['model']))
            for field in dataset['fields']:
                target=row['predictions'][field['id']];predictions=[p for p in field['predictions']if p['model']==family]
                require(len(predictions)==1,'Original single model prediction slot required');prediction=predictions[0]
                require(prediction==target['prediction']or(prediction.get('available')is False and digest(prediction)==target['expected_before_sha256']),'Do not replace a cached available prediction')
                prediction.clear();prediction.update(copy.deepcopy(target['prediction']))
    return out


def validate_recovered_dataset(dataset):
    """Return the original scientific dataset ID only for the exact reviewed panel."""
    value=load_input();key=dataset.get('source_dataset_id',dataset['id'])+'_'+dataset.get('marker','')
    group=value['groups'].get(key);require(group is not None,'Unsupported breast gallery marker/source dataset')
    if not group['existing_dataset']:
        require(dataset==group['new_dataset'],'Marker panel differs from its fixed native export')
    else:
        verify_existing_fields(dataset,group);models={m['id']:m for m in dataset['models']}
        for family,row in group['models'].items():
            require(models.get(family)==row['model'],'Recovered original selected model differs')
            for field in dataset['fields']:
                require([p for p in field['predictions']if p['model']==family]==[row['predictions'][field['id']]['prediction']],'Recovered native prediction differs')
    return group['source_dataset_id']


def native_test_evidence(dataset,model,run):
    """Bind archived numeric report identity only; diagnostic ER never gains score authority."""
    value=load_input();key=dataset.get('source_dataset_id',dataset['id'])+'_'+dataset.get('marker','')
    group=value['groups'].get(key);require(group is not None,'Original recovered scientific dataset/marker required')
    family=model.get('id');row=group['models'].get(family)
    require(row is not None,'Only the exact reviewed native model can bind its original TEST report')
    expected=row['model']if group['existing_dataset']else next(m for m in group['new_dataset']['models']if m['id']==family)
    evidence=row['native_inference_evidence']
    require(model==expected and run.get('id')==family+'_'+key and run.get('model')==family and run.get('datasets')==[group['source_dataset_id']]and run.get('marker')==group['marker'],'Recovered selected state belongs to another scientific run')
    require(digest(run.get('evaluations'))==evidence['existing_full_VAL_TEST_objects_sha256']and model['checkpoint_sha256']==evidence['selected_checkpoint_sha256'],'Original whole scientific evaluations and selected native checkpoint must match their reviewed archived report')
    rows=[e for e in run['evaluations']if e.get('dataset')==group['source_dataset_id']and e.get('marker')==group['marker']and e.get('split')=='test'and e.get('rankable')is True and e.get('n')==group['n']and e.get('manifest_sha256')==MANIFEST]
    require(len(rows)==1,'Original full TEST scientific evidence required')
    return rows


def install_assets(dist,source_assets=None):
    dist=Path(dist);value=load_input();total=0
    for relative,record in value['assets'].items():
        target=dist/PREFIX/relative
        require(target.resolve().is_relative_to(dist.resolve()),'Native asset destination escapes the site')
        if target.exists():require(target.is_file()and not target.is_symlink()and target.stat().st_size==record['bytes']and sha(target)==record['sha256'],'Native display asset differs from the exact export')
        else:
            require(source_assets is not None,'Missing committed native breast gallery asset')
            source=Path(source_assets)/relative
            require(source.is_file()and not source.is_symlink()and source.stat().st_size==record['bytes']and sha(source)==record['sha256'],'Exact native CPU display export required')
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        total+=record['bytes']
    return dict(native_predictions=900,comparison_prediction_images=800,diagnostic_prediction_images=100,new_marker_reference_images=120,display_assets=1020,asset_bytes=total,new_training=0,score_changes=0)
