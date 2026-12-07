"""Ten native fluorescence inputs; exact legacy field bindings, no predictions."""
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil

INPUT=Path(__file__).resolve().parent/'immutable_publication_inputs/orion_gallery_inputs.json'
INPUT_SHA='886ad9101ae323e9fd7f4a632022d05a3efd1a837927b2179325dbf687b91535'
PROFILE='orion_native_inputs_20261207_v1'
MANIFEST='32bb489468f10d4a85d6e1d294bfb24d6fdf46ac1e9cee5d911bad9b708cc298'
LOADER='0c5b3a63222a0a5a80a4d56117521112f4694ffa79b01ab50b2ec0f5a933c3c5'
PREFIX='images/gallery_recovered_20261207/orion/'

def require(value,message):
    if not value:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()


def load_input():
    require(INPUT.is_file()and not INPUT.is_symlink()and sha(INPUT)==INPUT_SHA,'Exact reviewed native ORION gallery input required')
    value=json.loads(INPUT.read_text())
    require(value['schema']=='reviewed_native_ORION_gallery_inputs_v1'and value['recovery_profile']==PROFILE and value['manifest_sha256']==MANIFEST and value['loader_sha256']==LOADER and set(value['fields'])=={str(i)for i in range(10)}and len(value['assets'])==190,'Exact ten original native TEST input fields required')
    for fid,row in value['fields'].items():
        item=row['input']
        require(item['recovery_profile']==PROFILE and item['test_index']==int(fid)and item['native_input_loader_sha256']==LOADER and item['source_manifest_sha256']==MANIFEST and item['native_tensor_shape']==[17,256,256]and row['source_id']=='sha256:'+item['source_file_sha256'],'Native original17-channel source/field identity required')
        require(item['recovered_legacy_prediction_bindings']==row['legacy_prediction_bindings']and all(b['field_id']==fid and b['input_sha256']is None and b['conditioned_tensor_hash_known']is False and b['binding_kind']=='original_fixed_TEST_field_identity'for b in row['legacy_prediction_bindings']),'Legacy binding must remain exact field evidence, never a claimed conditioned-tensor hash')
        require(len(item['channels'])==17 and [c['id']for c in item['channels']]==[str(i)for i in range(17)],'All original channels in order must remain available')
    for relative,record in value['assets'].items():
        require(not Path(relative).is_absolute()and '..'not in Path(relative).parts and re.fullmatch(r'[0-9a-f]{64}',record['sha256'])and record['bytes']>0,'Safe exact native display asset required')
    return value


def recovered_legacy_prediction(dataset,field,model,prediction):
    """Strict exception for previously cached predictions with an unknown input hash."""
    if dataset.get('id')!='orion'or dataset.get('manifest_sha256')!=MANIFEST:return False
    fid=str(field.get('id'));row=load_input()['fields'].get(fid)
    if row is None or field.get('index')!=int(fid)or field.get('input')!=row['input']or field.get('source_id')!=row['source_id']:return False
    if any(field.get('target',{}).get(k)!=v for k,v in row['expected_target'].items()):return False
    if hashlib.sha256(str(field.get('target_id','')).encode()).hexdigest()!=row['target_id_sha256']:return False
    if 'input_sha256'not in prediction or prediction['input_sha256']is not None:return False
    matches=[b for b in row['legacy_prediction_bindings']if b['model']==model.get('id')and b['run_id']==model.get('run_id')and b['checkpoint_sha256']==model.get('checkpoint_sha256')]
    if len(matches)!=1:return False
    return digest(prediction)==matches[0]['original_prediction_object_sha256']


def validate_recovered_input(dataset,field):
    require(dataset.get('id')=='orion'and dataset.get('manifest_sha256')==MANIFEST,'Recovered input proof applies only to original ORION TEST')
    row=load_input()['fields'].get(str(field.get('id')))
    require(row is not None and field.get('index')==int(field['id'])and field.get('source_id')==row['source_id']and field.get('input')==row['input'],'Exact original native ORION input display/source identity required')
    require(hashlib.sha256(str(field.get('target_id','')).encode()).hexdigest()==row['target_id_sha256']and all(field.get('target',{}).get(k)==v for k,v in row['expected_target'].items()),'Recovered source field must retain the original cached chemical reference')
    return True


def integrate(gallery):
    """Return a copied gallery changing only ten verified input/source identities."""
    value=load_input();out=copy.deepcopy(gallery);datasets=[d for d in out['datasets']if d['id']=='orion']
    require(len(datasets)==1,'Exactly one existing ORION gallery required');dataset=datasets[0]
    require(dataset['manifest_sha256']==MANIFEST and dataset['n']==10952 and [f['index']for f in dataset['fields']]==list(range(10)),'Existing original ordered gallery cohort required')
    for field in dataset['fields']:
        fid=field['id'];row=value['fields'][fid]
        require(hashlib.sha256(field['target_id'].encode()).hexdigest()==row['target_id_sha256']and all(field['target'].get(k)==v for k,v in row['expected_target'].items()),'Native input must match the exact existing chemical reference identity')
        require(not field['input'].get('available')or field['input']==row['input'],'Do not replace an already available input with a different display/source')
        available={p['model']:p for p in field['predictions']if p.get('available')}
        for binding in row['legacy_prediction_bindings']:
            old=available.get(binding['model'])
            require(old is not None and digest(old)==binding['original_prediction_object_sha256'],'An original cached prediction changed or disappeared during input recovery')
        field['input']=copy.deepcopy(row['input']);field['source_id']=row['source_id']
    return out


def install_assets(dist,source_assets=None):
    """Verify existing committed files; copy only new, exact CPU-exported PNGs."""
    dist=Path(dist);value=load_input();total=0
    for relative,record in value['assets'].items():
        target=dist/PREFIX/relative
        if target.exists():require(target.is_file()and not target.is_symlink()and sha(target)==record['sha256'],'Native input asset differs from the reviewed export')
        else:
            require(source_assets is not None,'Missing committed native ORION input asset')
            source=Path(source_assets)/relative
            require(source.is_file()and not source.is_symlink()and source.stat().st_size==record['bytes']and sha(source)==record['sha256'],'Exact CPU-exported native input asset required')
            target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(source,target)
        total+=record['bytes']
    return dict(native_input_fields=10,native_display_assets=190,asset_bytes=total,legacy_cached_prediction_field_bindings=sum(len(r['legacy_prediction_bindings'])for r in value['fields'].values()),new_prediction_images=0)
