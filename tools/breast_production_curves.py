"""Production scalar curves only for16 native architectures+14 references+3legacy.

This component neither adds evaluations nor changes adequacy, completion, or
technical-gate publication flags. Actual gates authorize interpreting history as
production; technical/private histories are never candidates.
"""
from __future__ import annotations
import copy,hashlib,json,math,re
from pathlib import Path
from breast_campaign_results import require,read,sha,bound_file,merge_raw_history,HEX
from native_breast_status import native_digest
from native_breast_finals import extract

PROFILES={
 'c4d87f20a9813208a618c9220d8db13fab5b63f1ca14f16cf84a17b9071f2a0e':dict(folder='breast_architectures_20261130',controller='run_breast_architectures.py',review='f3f181ac397cb87b66dbadb7a6f6c03c3d2bfeccfbad88cab28657801d15c8c8',models={'uformer','swinir'},count=763,tasks=16,kind='architecture'),
 '6043d7022ea6193f1364c6ed77c72aec2df3b34db8d9c4f4ea6fda8c67212795':dict(folder='breast_recent_reference_migrations_20261130',controller='run_recent_reference_migrations.py',review='630a33c71f08633ca78ca5344605a4d2b407319040c7890a23d3687e728993c3',models={'m2plgan','sheafstain'},count=810,tasks=14,kind='reference'),
 '94a7f04bf47a59365574bde62f38a3c56d529e3e07487668deb16bb0e88f76b3':dict(folder='breast_gaps_20261130/native_continuations',controller='run_breast_continuation.py',review='87bc9b39fee255ad33a3c09868f114126fee6fe66c017cb8295e3a9ec13072eb',models={'hat','i2sb','palette'},count=765,tasks=3,kind='legacy')}
REQUIRED={'config.yml','training_source.json','status.json','history.jsonl','source_check.json','gate/smoke_receipt.json'}


def load_profiles(workspace):
 workspace=Path(workspace);out={}
 for source,definition in PROFILES.items():
  p=dict(definition);base=workspace/'artifacts'/p['folder'];code=base/'source_snapshot/code';manifest=read(base/'source_manifest.json');review=read(base/'independent_source_review.json')
  require(sha(base/'independent_source_review.json')==p['review']and review.get('passed')is True and review['source_sha256']==manifest['sha256']==source and len(manifest['files'])==p['count'],'Exact independently reviewed curves source required')
  for rel,row in manifest['files'].items():
   path=code/rel;require(path.resolve().is_relative_to(code.resolve())and not path.is_symlink()and path.stat().st_size==row['bytes']and sha(path)==row['sha256'],'Immutable curves source changed '+rel)
  if p['kind']=='architecture':
   from breast_architecture_status import reviewed
  elif p['kind']=='reference':
   from reference_breast_status import reviewed
  else:
   from legacy_breast_status import reviewed
  rows=reviewed(base/'prepared/campaign.json',base/'independent_source_review.json',base/'deployment/release_receipt.json');rows={rid:b for rid,b in rows.items()if b['task']['model']in p['models']};require(len(rows)==p['tasks'],'Exact source-bound33 curves task population required')
  controller=code/'scripts'/p['controller'];require(sha(controller)==review['controller_sha256'],'Actual native curves controller differs')
  ns=dict(copy=copy,json=json,hashlib=hashlib,math=math,re=re,Path=Path,__file__=str(controller),sha256=sha)
  names={'recipe_digest','verify_gate'}
  if p['kind']=='architecture':names|={'NATIVE_CAPACITIES'}
  elif p['kind']=='reference':names|={'valid_sha','verify_late_feature_probe','gate_configuration'}
  else:
   names|={'NATIVE_CAPACITIES','UNPAIRED_CAPACITIES','verify_capacity','uses_discriminator'}
   extract(code/'src/virtual_staining/hemit_specialist_gate.py',ns,{'NAMES'})
  extract(controller,ns,names)
  p.update(source=source,base=base,code=code,manifest=manifest,rows=rows,verify_gate=ns['verify_gate'],controller_sha256=sha(controller));out[source]=p
 require(sum(len(p['rows'])for p in out.values())==33,'Only exact33 production-curve lineages allowed');return out


def verify_record(run,record,profile,workspace):
 import yaml
 rid=run['id'];require(rid in profile['rows']and run.get('source_sha256')==profile['source'],'Curve run/source differs')
 task=profile['rows'][rid]['task'];paths={n:bound_file(row,Path(workspace))for n,row in record['files'].items()}
 capture=read(bound_file(record['capture'],Path(workspace)))
 require(capture.get('schema')=='breast_production33_raw_capture_v1'and capture.get('captured_utc')==record['captured_utc']and all(capture.get(k)is True for k in ['read_only','no_model_imports','no_checkpoint_deserialization']),'Actual read-only production envelope required')
 observed=[r for r in capture['records']if r['run_id']==rid];require(len(observed)==1,'Exact actual curve run required');observed=observed[0]
 for name,path in paths.items():
  if name=='source_check.json':require(read(path)==capture['sources'][profile['source']],'Actual source envelope differs')
  elif name=='preflight_capture.json':require(read(path)==observed['preflight'],'Actual preflight envelope differs')
  else:
   raw=observed['files'].get(name,{});require(raw.get('exists')is True and raw['text'].encode()==path.read_bytes()and raw['sha256']==sha(path),'Actual production-only raw file differs '+name)
 require(REQUIRED<=set(paths),'Production history/source/status or completed native gate absent')
 for name in ['config.yml','training_source.json','status.json','history.jsonl']:
  require(observed['files'][name]['remote_path']==task['run_dir']+'/'+name,'Technical/foreign history cannot become production curves')
 require(observed['files']['gate/smoke_receipt.json']['remote_path']==task['smoke_run']+'/smoke_receipt.json','Foreign native gate')
 source=read(paths['source_check.json']);require(source.get('passed')is True and source.get('actual_sha256')==profile['source']and source.get('code_dir')==task['code_dir']and source.get('full_inventory')==profile['manifest']['files'],'Actual complete763/810/765-file source inventory differs')
 cfg=yaml.safe_load(paths['config.yml'].read_text());require(native_digest(cfg)==run.get('scientific_config_sha256')==task['scientific_config_sha256']and cfg['data']['datasets']==[task['dataset']]and cfg['data']['marker']==task['marker']and cfg['data']['crop_size']==256 and all(cfg['data'].get('max_'+s+'_samples')is None for s in ['train','val','test'])and cfg['paired_protocol']['split_counts']==task['full_split_counts'],'Exact full-cohort production recipe differs')
 origin=read(paths['training_source.json']);require(origin.get('source_sha256')==profile['source']and origin.get('controller_sha256')==profile['controller_sha256']and origin.get('scientific_config_sha256')==task['scientific_config_sha256']and origin.get('world_size')==4 and origin.get('model')==task['model']and origin.get('code_dir')==task['code_dir'],'Actual native four-rank production source missing')
 profile['verify_gate'](read(paths['gate/smoke_receipt.json']),task,cfg)
 rows=[json.loads(line)for line in paths['history.jsonl'].read_text().splitlines()if line.strip()];require(rows,'No actual production validation points yet')
 last=0
 for row in rows:
  position=row.get('global_step',row.get('step'));require(type(position)is int and position>last,'Strict original production update axis required');last=position
  validation=row.get('validation',{});require(validation and validation.get('samples',task['full_split_counts']['val'])==task['full_split_counts']['val']and cfg['validation'].get('unpadded')is True,'Technical/partial validation cannot enter production trajectory')
  for group in ['train','validation']:
   require(all(type(v)in(int,float)and math.isfinite(v)for k,v in row.get(group,{}).items()),'Nonfinite/nonnumeric original scalar history')
 status=read(paths['status.json']);require(status.get('step',status.get('global_step',-1))>=last,'History ahead of current saved native status')
 if task.get('parent_step')is not None:
  binding=next((r for r in task.get('parent_metadata_bindings',[])if r['path'].endswith('/history.jsonl')),None)
  if binding is not None:
   parent=profile['base']/'prepared'/binding['archived_path'];require(sha(parent)==binding['sha256']and paths['history.jsonl'].read_bytes().startswith(parent.read_bytes()),'Original production prefix differs')
  else:
   require(profile['kind']=='legacy'and 'continuation_provenance.json'in paths,'Reviewed original production history binding missing')
   provenance=read(paths['continuation_provenance.json']);n=provenance.get('history_parent_bytes');raw=paths['history.jsonl'].read_bytes()
   require(provenance.get('parent_run_dir')==task['parent_run_dir']and provenance.get('parent_checkpoint')==task['parent_checkpoint']and provenance.get('parent_step')==task['parent_step']and provenance.get('copied_parent_history_once')is True and provenance.get('legacy_rng_boundary_disclosed')==cfg['native_continuation']['legacy_rng_boundary_disclosed']and type(n)is int and 0<n<=len(raw)and hashlib.sha256(raw[:n]).hexdigest()==provenance.get('history_parent_sha256'),'Actual source-bound legacy copied prefix differs')
   parent_rows=[json.loads(line)for line in raw[:n].decode().splitlines()if line.strip()];require(parent_rows and parent_rows[-1].get('step',parent_rows[-1].get('global_step'))<=task['parent_step'],'Legacy copied prefix exceeds original parent position')
 return dict(paths=paths,rows=rows,task=task,last_position=last,cfg=cfg)


def import_curves(run,record,profile,workspace):
 """Fail closed per run; existing scientific objects/flags stay untouched."""
 result=copy.deepcopy(run)
 try:bound=verify_record(run,record,profile,workspace)
 except(ValueError,KeyError,FileNotFoundError)as exc:
  return result,dict(eligible=False,reason=str(exc),run_id=run['id'],captured_utc=record.get('captured_utc'))
 merge_raw_history(result,bound['paths']['history.jsonl']);result['curve_snapshot_utc']=record['captured_utc'];result['curves_source_sha256']=profile['source'];result['curve_source']=dict(file=str(bound['paths']['history.jsonl'].relative_to(Path(workspace))),sha256=sha(bound['paths']['history.jsonl']),production_only=True);result['curve_scope']='Original full-cohort production validation; any historical prefix belongs to the reviewed original producer, never the technical/private gate.'
 return result,dict(eligible=True,run_id=run['id'],source_sha256=profile['source'],last_position=bound['last_position'],production_history_rows=len(bound['rows']),captured_utc=record['captured_utc'])
