"""Isolated exact10 SHEAF native reference-migration final qualification.

Only raw source-bound evidence authorizes scores. No ML imports/checkpoint
payloads; frozen native gate/adequacy functions execute as metadata-only AST.
"""
from __future__ import annotations
import ast,copy,hashlib,json,math,re
from pathlib import Path
from breast_campaign_results import require,read,sha,bound_file,HEX,DATASETS,merge_raw_history
from native_breast_status import native_digest
from native_breast_finals import extract,_function,_dump,CORE,finite

ARTIFACT='artifacts/breast_sheaf10_20261201'
SOURCE='6043d7022ea6193f1364c6ed77c72aec2df3b34db8d9c4f4ea6fda8c67212795'
PROFILES={SOURCE:dict(folder='breast_recent_reference_migrations_20261130',controller='run_recent_reference_migrations.py',adequacy='recent_breast_adequacy.py',review='630a33c71f08633ca78ca5344605a4d2b407319040c7890a23d3687e728993c3',campaign='02c4c8d135e38bfeb57ea9882bab8ade2c04645957fa916af01d65104293472b',count=810,model='sheafstain',models={'sheafstain'},tasks=10,reference=True,completion='recent_native_breast_continuation_complete_v1')}
REQUIRED={'config.yml','status.json','launch_state.json','training_source.json','history.jsonl','allocation_time.jsonl','final_evaluation.json','training_complete.json','heldout_val_cache.json','heldout_test_cache.json','gate/smoke_receipt.json','gate/resume_provenance.json','source_check.json','selected_checkpoint.json','preflight_capture.json','parent_last_migration.json','parent_selected_migration.json','continuation_provenance.json','gate/late_feature_probe/receipt.json'}


def expected_ids():
 return {f'recent_native_continuation__sheafstain_{d}_{m}_20261130'for d,m in [('BCI','HER2'),('HER2Match','HER2'),*[(d,m)for d in ['MIST','IHC4BC']for m in ['HER2','ER','PR','Ki67']]]}


def metric_equivalence(code,workspace,kind,controller_name):
 code=Path(code);canonical=Path(workspace)/'artifacts/her2match_complete_20261123/frozen_v1/code';native=code/'src/virtual_staining';original=canonical/'src/virtual_staining'
 require(sha(native/'metrics.py')=='1d4f01fc42e767f9d5d09742426264a0fc76be7b2f4c1a820801cee45dc5e930'and sha(original/'metrics.py')=='3a455ba39d34b1170bdbfd32636793c8b3ec8d04c2b6b1216615f58959d8f584','Pinned RGB metric components required')
 require(sha(native/'breast_data.py')==sha(original/'breast_data.py')=='3097ddf8f5ae83501e23462c7f4bf612e630b3224d71522861c81b8768568ac8','Original RGB data arithmetic required')
 for name in ['batch_metrics','rgb_to_lab','forward']:
  require(_dump(_function(native/'metrics.py',name))==_dump(_function(original/'metrics.py',name)),'RGB arithmetic changed: '+name)
 def strip_names(node):
  node=copy.deepcopy(node)
  for parent in ast.walk(node):
   if hasattr(parent,'body')and isinstance(parent.body,list):
    parent.body=[n for n in parent.body if not(isinstance(n,ast.Assign)and any(isinstance(t,ast.Attribute)and isinstance(t.value,ast.Name)and t.value.id=='self'and t.attr=='names'for t in n.targets))and not(isinstance(n,ast.Expr)and isinstance(n.value,ast.Call)and isinstance(n.value.func,ast.Attribute)and isinstance(n.value.func.value,ast.Attribute)and n.value.func.value.attr=='names')]
  return node
 require(_dump(strip_names(_function(native/'metrics.py','__init__')))==_dump(strip_names(_function(original/'metrics.py','__init__'))),'LPIPS/SSIM init changed beyond names bookkeeping')
 require(_dump(_function(native/'losses.py','ssim_loss'))==_dump(_function(original/'losses.py','ssim_loss')),'SSIM component differs')
 if kind in {'m2plgan','sheafstain'}:
  node=copy.deepcopy(_function(code/'scripts'/controller_name,'score_split'))
  class BreastBranch(ast.NodeTransformer):
   def visit_If(self,n):
    if ast.unparse(n.test)=="cfg['data']['task'] in {'he_to_mif', 'paired_he_to_rgb'}":return None
    if isinstance(n.test,ast.Name)and n.test.id=='has_dab':return [self.visit(x)for x in n.body]
    return self.generic_visit(n)
   def visit_Assign(self,n):
    key=ast.unparse(n.targets[0])
    if key in {'has_dab','dataset_name'}or key=='row'and ast.unparse(n.value)=='dict(n=n, metrics=scores)':return None
    if key=="row['dab']":n.targets=[ast.Name(id='dab',ctx=ast.Store())]
    return self.generic_visit(n)
   def visit_Return(self,n):
    expected="dict(n=n, manifest_sha256=identity['manifest_sha256'], per_dataset={dataset_name: row}, dataset_macro=scores)"
    if ast.unparse(n.value)==expected:
     n.value=ast.parse("dict(n=n, manifest_sha256=identity['manifest_sha256'], per_dataset={cfg['data']['datasets'][0]: dict(n=n, metrics=scores, dab=dab)}, dataset_macro=scores)",mode='eval').body
    return n
  node=ast.fix_missing_locations(BreastBranch().visit(node))
  require(_dump(node)==_dump(_function(canonical/'scripts/run_her2match_complete.py','score_split')),'Native breast-only full RGB/DAB accumulation changed')
 else:
  paired=Path(workspace)/'artifacts/new_datasets_20261125/deployment/source_snapshot/code/scripts/run_new_dataset_campaign.py'
  require(sha(paired)=='9c766aaa35b8d92fb5d0998a0135a67b41392235387962c61d5788258c7699a5','Pinned common paired scalar accumulator changed')
  source_path=code/'scripts'/controller_name;node=_function(source_path,'score_split');text=ast.get_source_segment(source_path.read_text(),node)
  text=text.replace("cfg['data'].get('target_space')","cfg['data']['target_space']")
  require(_dump(ast.parse(text).body[0])==_dump(_function(paired,'score_split')),'I2I-Mamba full scalar accumulation/normalization differs from frozen paired evaluator')
 return dict(schema='completed25_native_rgb_metric_equivalence_v2',rgb_arithmetic_ast_identical=True,lpips_init_identical_except_names=True,original_rgb_data_bytes_identical=True,ssim_ast_identical=True,full_split_accumulation_ast_verified=True,dab_accumulation_original=kind in {'m2plgan','sheafstain'},comparison_protocol='FP32 native256 · box11 SSIM · AlexNet LPIPS · per-dataset tile mean',crop_size=256,metric_files={n:sha(native/n)for n in ['metrics.py','breast_data.py','losses.py','breast_metrics.py']})


def load_profiles(workspace):
 workspace=Path(workspace);out={}
 for source,definition in PROFILES.items():
  p=dict(definition);base=workspace/'artifacts'/p['folder'];code=base/'source_snapshot/code';manifest=read(base/'source_manifest.json');review=read(base/'independent_source_review.json');campaign=base/'prepared/campaign.json'
  require(manifest['sha256']==source and len(manifest['files'])==p['count']and sha(base/'independent_source_review.json')==p['review']and review.get('passed')is True and review['source_sha256']==source and review['campaign_sha256']==sha(campaign)==p['campaign'],'Exact independently reviewed source/campaign required')
  for rel,row in manifest['files'].items():
   file=code/rel;require(file.resolve().is_relative_to(code.resolve())and not file.is_symlink()and file.stat().st_size==row['bytes']and sha(file)==row['sha256'],'Frozen source changed '+rel)
  h=hashlib.sha256()
  for directory in ['src','scripts','configs/priority_suite','hpc']:
   for file in sorted((code/directory).rglob('*')):
    if file.is_file()and file.suffix in {'.py','.yml','.slurm','.sh'}and'__pycache__'not in file.parts:h.update(str(file.relative_to(code)).encode());h.update(file.read_bytes())
  require(h.hexdigest()==source,'Full native runtime fingerprint differs')
  if p.get('reference'):
   from reference_breast_status import reviewed
  elif p['model']=='m2plgan':
   from recent_breast_status import reviewed
  else:
   from breast_architecture_status import reviewed
  rows=reviewed(campaign,base/'independent_source_review.json',base/'deployment/release_receipt.json');rows={rid:b for rid,b in rows.items()if b['task']['model']in p['models']}
  require(len(rows)==p['tasks']and set(rows)<=expected_ids(),'Exact reviewed SHEAF10 task scope required')
  controller=code/'scripts'/p['controller'];require(sha(controller)==review['controller_sha256'],'Frozen controller differs')
  ns=dict(copy=copy,json=json,hashlib=hashlib,math=math,re=re,Path=Path,__file__=str(controller),sha256=sha)
  extract(controller,ns,{'recipe_digest','verify_gate','valid_sha','verify_late_feature_probe','gate_configuration'})
  extract(code/'scripts'/p['adequacy'],ns,{'replay','verify_guard'}|({'minimum','stopping'}if p['model']=='i2imamba'else set()))
  p.update(source=source,base=base,code=code,manifest=manifest,controller_sha256=sha(controller),rows=rows,verify_gate=ns['verify_gate'],replay=ns['replay'],metric_review=metric_equivalence(code,workspace,p['model'],p['controller']))
  supplement=read(workspace/ARTIFACT/'full_inventory_migration_capture.json')
  require(supplement.get('read_only')is True and supplement.get('no_checkpoint_deserialization')is True and supplement['groups'][source]['passed']is True and supplement['groups'][source]['files']==manifest['files'],'Actual complete763/808/810-file source inventory differs')
  p['supplement']=supplement['groups'][source];out[source]=p
 require(set().union(*(set(p['rows'])for p in out.values()))==expected_ids(),'Exact SHEAF10 final scope required')
 return out


def bound_raw(record,profile,workspace):
 paths={name:bound_file(row,Path(workspace))for name,row in record['files'].items()};require(REQUIRED<=set(paths),'Full raw gate/history/cache/final/selected evidence missing')
 capture=read(bound_file(record['capture'],Path(workspace)))
 require(capture.get('schema')=='sheaf_breast10_raw_capture_v1'and capture.get('captured_utc')==record['captured_utc']and all(capture.get(k)is True for k in ['read_only','no_model_imports','no_checkpoint_deserialization']),'Actual read-only raw envelope required')
 rows=[r for r in capture['records']if r['run_id']in profile['rows']and r['run_id']==record['run_id']]
 require(len(rows)==1,'Exactly one raw actual run identity required');observed=rows[0]
 generated={'source_check.json':capture['sources'][profile['source']],'selected_checkpoint.json':observed['selected_checkpoint'],'preflight_capture.json':observed['preflight']}
 for name,path in paths.items():
  if name in generated:require(read(path)==generated[name],'Derived metadata differs from raw capture '+name)
  else:
   actual=observed['files'].get(name,{});require(actual.get('exists')is True and actual.get('sha256')==sha(path)and actual.get('text','').encode()==path.read_bytes(),'Raw evidence mismatch '+name)
 return paths,capture


def verify_training(task,record,profile,workspace):
 import yaml
 rid=task['public_run_id'];require(rid in expected_ids()and profile['rows'][rid]['task']==task and task['source_sha256']==profile['source'],'Unreviewed source/task cannot qualify')
 record=dict(record,run_id=rid);paths,capture=bound_raw(record,profile,workspace);cfg=yaml.safe_load(paths['config.yml'].read_text());counts=task['full_split_counts'];origin=read(paths['training_source.json']);status=read(paths['status.json'])
 require(native_digest(cfg)==task['scientific_config_sha256']and cfg['data']['datasets']==[task['dataset']]and cfg['data']['marker']==task['marker']and cfg['data']['crop_size']==256 and cfg['data']['task']=='breast_he_to_ihc'and cfg['data'].get('target_space','rgb')=='rgb'and all(cfg['data'].get('max_'+s+'_samples')is None for s in ['train','val','test'])and cfg['paired_protocol']['split_counts']==cfg['breast_protocol']['split_counts']==counts and cfg['validation']['fp32']is True and cfg['validation']['unpadded']is True,'Exact full original RGB native geometry/recipe/cohort required')
 tc=cfg['train'];reference=math.ceil(counts['train']/4)//2
 require(task['model']==cfg['model']['name']=='sheafstain'and cfg['model']['target_stain']=='dab'and tc['amp']=='fp32'and tc['batch_size']==2 and tc['constant_epochs']==tc['decay_epochs']==200 and tc['reference_steps_per_epoch']==reference and tc['max_steps']==400*reference and tc['vfm_fm_start_step']==350*reference and tc['min_lr_ratio']==.05 and cfg['native_continuation'].get('private_late_feature_probe_required')is True,'Exact full400-epoch SHEAF DAB/future-VFM recipe required')
 require(origin.get('source_sha256')==profile['source']and origin.get('controller_sha256')==profile['controller_sha256']and origin.get('scientific_config_sha256')==task['scientific_config_sha256']and origin.get('world_size')==4 and origin.get('model')==task['model']and origin.get('dataset')==task['dataset']and origin.get('code_dir')==task['code_dir'],'Actual native source/world/recipe differs')
 runtime=read(paths['source_check.json']);expected={rel:row for rel,row in profile['manifest']['files'].items()if any(rel.startswith(n+'/')for n in ['src','scripts','configs/priority_suite','hpc'])and Path(rel).suffix in {'.py','.yml','.slurm','.sh'}}
 require(runtime.get('passed')is True and runtime.get('actual_sha256')==profile['source']and runtime.get('code_dir')==task['code_dir']and runtime['files']==expected,'Actual full runtime source differs')
 pre=read(paths['preflight_capture.json']);require(pre.get('exists')is True and hashlib.sha256(pre['text'].encode()).hexdigest()==pre['sha256'],'Actual native data/asset preflight required');pre=json.loads(pre['text'])
 require(pre.get('passed')is True and pre.get('source_sha256')==profile['source']and pre.get('campaign_sha256')==profile['campaign']and pre.get('source_files_verified')==profile['count']and pre['cohort_counts'][task['dataset']+'/'+task['marker']]==counts and pre['native_asset_files_verified']>0 and pre['paired_paths_verified']>0,'Actual full source/data/asset preflight differs')
 require(status.get('complete')is True and status.get('early_stop')is True and status.get('budget_pause')is False and read(paths['launch_state.json']).get('phase')=='complete','Native terminal completion required')
 gate=read(paths['gate/smoke_receipt.json']);profile['verify_gate'](gate,task,cfg)
 require(gate.get('smoke_run')==task['smoke_run']and gate.get('recipe')==yaml.safe_load(profile['rows'][rid]['config'].read_text()),'Technical gate recipe/run identity differs')
 require(read(paths['gate/late_feature_probe/receipt.json'])==gate['late_feature_matching_probe'],'Actual saved private late-FM receipt differs from ordinary gate')
 def digests(v):
  if isinstance(v,dict):
   for k,x in v.items():
    if k.endswith('sha256')and isinstance(x,str):require(HEX.fullmatch(x),'Malformed native proof hash')
    digests(x)
  elif isinstance(v,list):
   for x in v:digests(x)
 digests(gate)
 provenance=read(paths['gate/resume_provenance.json']);require(provenance['step']==gate['first_leg_step']and provenance['checkpoint_sha256']==gate['first_leg_checkpoint_sha256'],'Two-leg actual checkpoint binding differs')
 before=provenance['native_learned_evidence'];after=gate['native_learned_evidence']
 require(before['fixed_parameters_sha256']==after['fixed_parameters_sha256']and before['full_state_sha256']!=after['full_state_sha256']and before['fixed_teacher']==after['fixed_teacher'],'Native dormant/full-state/UNI teacher resume differs')
 require(len(before['optimizers'])==len(after['optimizers'])==4 and before['optimizer_classes']==after['optimizer_classes'],'Every actual G/D/E/F optimizer must resume')
 rng=before.get('rng_resume',{});require(rng.get('world_size')==rng.get('rank_states')==rng.get('loader_states')==4 and rng.get('historical_stochastic_state_preserved')is True and all(HEX.fullmatch(rng.get(k,''))for k in ['rank_rng_sha256','loader_rng_sha256']),'Every first-leg actual rank/loader RNG proof required')
 pairs=list(zip(before['optimizers'],after['optimizers']))
 for old,new in pairs:
  require(all(old[k]==new[k]for k in ['parameter_names','parameters','parameter_tensors']),'Native optimizer registration/capacity changed across resume')
  require(HEX.fullmatch(old.get('learned_parameters_sha256',''))and old['learned_parameters_sha256']!=new['learned_parameters_sha256']and old['min_optimizer_step']==old['max_optimizer_step']==gate['first_leg_step']and old['max_optimizer_step']<new['min_optimizer_step'],'Every native branch must actually learn after resume')
 history=[json.loads(l)for l in paths['history.jsonl'].read_text().splitlines()if l.strip()];require(history and all('validation'in r for r in history),'Complete production-only scalar history required');adequacy=profile['replay'](cfg,history)
 require(adequacy['adequate']is True and status['step']==adequacy['last_full_validation_position'],'Full native horizon plus fresh patience not met')
 late=[r for r in history if r['step']>max(task['parent_step'],tc['vfm_fm_start_step'])]
 require(late and all(finite(r.get('train',{}).get('vfm_fm'))and r['train']['vfm_fm']>=0 and finite(r['train'].get('dab_intensity'))and r['train']['dab_intensity']>=0 for r in late)and any(r['train']['vfm_fm']>0 for r in late),'Actual production DAB and350-epoch VFM loss evidence required')
 selected_row=min(history,key=lambda r:float(r['validation'][cfg['validation']['selection_metric']]))
 require(math.isclose(status['best_metric'],selected_row['validation']['lpips'],rel_tol=1e-7,abs_tol=1e-7),'Selected raw LPIPS minimum differs')
 selected=read(paths['selected_checkpoint.json']);identity=selected.get('identity_before',{})
 require(selected.get('exists')is True and selected.get('path')==task['run_dir']+'/best.pt'and HEX.fullmatch(selected.get('sha256',''))and identity==selected.get('identity_after')and identity.get('nlink')==1 and all(type(identity.get(k))is int and identity[k]>0 for k in ['device','inode','bytes','mtime_ns','ctime_ns'])and selected.get('read_only')is True and selected.get('no_deserialization')is True,'Actual stable selected-best portable identity/fullSHA required')
 if task['model']=='sheafstain':
  capsule=profile['supplement']['runs'][rid]
  for name,key in [('parent_last_migration.json','parent_checkpoint'),('parent_selected_migration.json','parent_selected_checkpoint')]:
   row=capsule[name];require(row.get('exists')is True and hashlib.sha256(row['text'].encode()).hexdigest()==row['sha256'],'Actual parent migration receipt missing');proof=json.loads(row['text'])
   require(proof==read(paths[name])and proof['parent_checkpoint']==task[key]and proof.get('passed')is True and proof.get('original_parent_unchanged')is True and proof.get('actual_inspection_world_size')==4 and proof.get('actual_inspection_device')=='cuda'and proof.get('model_optimizer_EMA_LR_scheduler_sampler_RNG_reset')is False and proof.get('nonlearned_stopping_counters_reset_only')is True and HEX.fullmatch(proof.get('protected_native_state_sha256','')),'Exact all-state parent migration proof differs')
   expected_position=task['parent_best_step']if key=='parent_selected_checkpoint'else task['parent_step'];learned=proof['native_learned_evidence'];rng=learned['rng_resume']
   require(proof['parent_step']==learned['global_step']==expected_position and proof['child_checkpoint']==task['run_dir']+('/best.pt'if key=='parent_selected_checkpoint'else'/last.pt')and HEX.fullmatch(proof.get('child_checkpoint_sha256',''))and len(learned['optimizers'])==4 and rng.get('world_size')==rng.get('rank_states')==rng.get('loader_states')==4 and rng.get('historical_stochastic_state_preserved')is True,'Exact original native G/D/E/F/RNG state and selected position required')
  binding=next(b for b in task['parent_metadata_bindings']if b['path'].endswith('/history.jsonl'));parent=profile['base']/'prepared'/binding['archived_path'];raw=parent.read_bytes();require(sha(parent)==task['parent_metadata_sha256']['history.jsonl']and paths['history.jsonl'].read_bytes().startswith(raw),'Original full parent validation history prefix differs')
  lineage=read(paths['continuation_provenance.json']);require(lineage==json.loads(capsule['continuation_provenance.json']['text'])and lineage.get('parent_run_dir')==task['parent_run_dir']and lineage.get('parent_checkpoint')==task['parent_checkpoint']and lineage.get('parent_step')==task['parent_step']and lineage.get('copied_parent_history_once')is True and lineage.get('history_parent_bytes')==len(raw)and lineage.get('history_parent_sha256')==sha(parent)and lineage.get('historical_stochastic_state_preserved')is True and lineage.get('legacy_rng_boundary_disclosed')is False,'Original typed history/RNG continuation lineage differs')
 return dict(task=task,cfg=cfg,paths=paths,capture=capture,status=status,history=history,adequacy=adequacy,selected=selected,best=selected_row,gate=gate)


def qualify_final(task,record,profile,workspace):
 bound=verify_training(task,record,profile,workspace);paths=bound['paths'];cfg=bound['cfg'];report=read(paths['final_evaluation.json']);completion=read(paths['training_complete.json']);counts=task['full_split_counts'];selected=bound['selected']
 require(report.get('source_sha256')==profile['source']and report.get('checkpoint')==task['run_dir']+'/best.pt'and report.get('checkpoint_sha256')==selected['sha256']and report.get('protocol')==cfg['paired_protocol']and report.get('metric_protocol')==cfg['paired_protocol']['metric_protocol']and report.get('evaluation_scope')=='in_domain_frozen_split'and report.get('clinical_score_evaluation')is False and report.get('full_split_counts')=={s:counts[s]for s in ['val','test']}and set(report.get('full_splits',{}))=={'val','test'}and report['position'].get('global_step',report['position'].get('step'))==bound['best'].get('step',bound['best'].get('global_step')),'Full selected source-bound report differs')
 for split in ['val','test']:
  row=report['full_splits'][split];n=counts[split];value=row.get('per_dataset',{}).get(task['dataset'],{})
  require(row.get('n')==n and row.get('manifest_sha256')==cfg['breast_protocol']['manifest_sha256'][split]and set(row.get('per_dataset',{}))=={task['dataset']}and value.get('n')==n and set(value.get('metrics',{}))==CORE and all(finite(v)for v in value['metrics'].values())and row.get('dataset_macro')==value['metrics'],'Partial/nonfinite/wrong native marker split')
  if task['model']=='sheafstain':
   dab=value.get('dab',{});require(dab.get('samples')==n and all(finite(dab.get(k))for k in ['mean_absolute_error','mean_pred','mean_target'])and(dab.get('correlation')is None or finite(dab['correlation'])and -1<=dab['correlation']<=1),'Actual native RGB DAB summary invalid')
  cache=read(paths['heldout_'+split+'_cache.json']);inference=hashlib.sha256(json.dumps({k:cfg[k]for k in ['model','data','validation','paired_protocol']},sort_keys=True).encode()).hexdigest()
  require(cache.get('result')==row and cache.get('identity')==dict(checkpoint_sha256=selected['sha256'],manifest_sha256=row['manifest_sha256'],inference_sha256=inference,source_sha256=profile['source']),'Full held-out cache/checkpoint identity differs')
 require(completion.get('schema')==profile['completion']and completion.get('complete')is True and completion.get('source_sha256')==profile['source']and completion.get('scientific_config_sha256')==task['scientific_config_sha256']and completion.get('final_report_sha256')==sha(paths['final_evaluation.json'])and completion.get('history_sha256')==sha(paths['history.jsonl'])and completion.get('selected_checkpoint_sha256')==selected['sha256']and completion.get('adequacy')==bound['adequacy']and completion.get('test_used_for_selection')is False,'Native completion/history/full-report proof differs')
 if task['model']=='sheafstain':require(completion.get('legacy_rng_boundary_disclosed')is False and completion.get('historical_stochastic_state_preserved')is True and completion.get('exact_raw_minimum_selector')is True,'Complete original stochastic continuation proof required')
 parent_binding=next(r for r in task['parent_metadata_bindings']if r['path'].endswith('/allocation_time.jsonl'));parent_path=profile['base']/'prepared'/parent_binding['archived_path'];parent_raw=parent_path.read_bytes();allocation_raw=paths['allocation_time.jsonl'].read_bytes()
 require(sha(parent_path)==parent_binding['sha256']and allocation_raw.startswith(parent_raw),'Original allocation-event prefix differs')
 events=[json.loads(line)for line in allocation_raw.decode().splitlines()if line.strip()];parents=[json.loads(line)for line in parent_raw.decode().splitlines()if line.strip()]
 require(events and len({(e['job_id'],e['restart'],e['start_unix'],e['end_unix'])for e in events})==len(events)and all(e.get('world_size')==4 and all(finite(e.get(k))for k in ['seconds','start_unix','end_unix'])and e['seconds']>=0 and math.isclose(e['seconds'],e['end_unix']-e['start_unix'],rel_tol=1e-6,abs_tol=.01)for e in events),'Unique actual four-GPU allocation accounting required')
 hours=sum(e['seconds']for e in events)/3600;parent_hours=sum(e['seconds']for e in parents)/3600
 require(math.isclose(report['training_hours'],hours,rel_tol=1e-12,abs_tol=1e-9)and math.isclose(report['gpu_hours'],4*hours,rel_tol=1e-12,abs_tol=1e-9),'Full native-lineage hours must equal actual allocation events once')
 bound.update(report=report,completion=completion,allocation_accounting=dict(unique_events=len(events),parent_events=len(parents),child_events=len(events)-len(parents),parent_training_hours=parent_hours,child_training_hours=hours-parent_hours,total_native_lineage_training_hours=hours,gpu_hours=4*hours,production_history_timing_not_used=True));return bound


def import_final(run,record,profile,workspace,source):
 rid=run['id'];require(rid in profile['rows']and run.get('source_sha256')==profile['source'],'Unreviewed final public lineage');task=profile['rows'][rid]['task'];bound=qualify_final(task,record,profile,workspace);require(run.get('scientific_config_sha256')==task['scientific_config_sha256'],'Public recipe differs')
 from refresh_live_results import evaluation_id,metrics
 report=bound['report'];result=copy.deepcopy(run);evidence=source(bound['paths']['final_evaluation.json'],'Full native selected breast evaluation; exact source/gate/horizon/history/cache proof');review=profile['metric_review'];reviewsha=hashlib.sha256((json.dumps(review,sort_keys=True,separators=(',',':'),ensure_ascii=False)+'\n').encode()).hexdigest();old={e['id']:e for e in result['evaluations']}
 for split,row in report['full_splits'].items():
  dataset=DATASETS[task['dataset']];label=f'Box SSIM · 256px · n={row["n"]:,}';eid=evaluation_id(rid,dataset,split,label,row['n']);per=row['per_dataset'][task['dataset']];values=metrics(per['metrics']);extra={}
  if 'dab'in per:
   dab=per['dab'];values.update({k:v for k,v in dict(dab_od_mae=dab['mean_absolute_error'],dab_correlation=dab['correlation'],dab_pred_mean=dab['mean_pred'],dab_target_mean=dab['mean_target']).items()if v is not None});extra['dab_samples']=dab['samples']
  if eid in old:require(old[eid].get('checkpoint_sha256')==report['checkpoint_sha256']and old[eid]['metrics']==values,'Previously published entire selected result cannot change');continue
  result['evaluations'].append(dict(id=eid,dataset=dataset,marker=task['marker'],split=split,n=row['n'],protocol=label,metrics=values,rankable=True,partial=False,coverage={k:row['n']for k in values},manifest_sha256=row['manifest_sha256'],checkpoint_sha256=report['checkpoint_sha256'],metric_protocol=report['metric_protocol'],comparison_protocol=review['comparison_protocol'],comparison_protocol_review_sha256=reviewsha,crop_size=256,training_source_sha256=profile['source'],evaluation_source_sha256=profile['source'],evidence=dict(file=evidence['file'],sha256=evidence['sha256']),as_of=record['captured_utc'],**extra))
 result.update(evaluation_complete=True,training_complete=True,gate_passed=True,native_gate_verification_pending=False,result_verification_pending=False,native_adequacy_verified=True,native_adequacy=bound['adequacy'],checkpoint_sha256=report['checkpoint_sha256'],selection=report['selection'],position=report['position'],independent_final_qualification_pending=False,full_evaluation_source_sha256=profile['source'])
 for key in ['training_hours','gpu_hours','evaluation_seconds']:require(finite(report.get(key))and report[key]>=0,'Finite full allocation accounting required');result[key]=report[key]
 if not result.get('execution_active'):result['state']='Evaluated'
 merge_raw_history(result,bound['paths']['history.jsonl']);result['curve_snapshot_utc']=record['captured_utc'];result['curves_source_sha256']=profile['source'];result['curve_source']=dict(file=str(bound['paths']['history.jsonl'].relative_to(Path(workspace))),sha256=sha(bound['paths']['history.jsonl']),production_only=True)
 return result,review


def admit_qualified(policy,qualified_ids):
 result=copy.deepcopy(policy);ids=set(qualified_ids);require(ids<=expected_ids()and ids<=set(policy['eligible_run_ids']),'Only exact10 qualified native SHEAF breast runs can leave status-only')
 result['status_only_run_ids']=[rid for rid in result.get('status_only_run_ids',[])if rid not in ids];result['completed_breast_qualified_run_ids']=sorted(set(result.get('completed_breast_qualified_run_ids',[]))|ids);return result
