"""Eight reviewed production histories; presentation only, never score authority."""
import copy
import csv
import hashlib
import io
import json
import math
from pathlib import Path

MIST_PR='architecture__m2plgan_MIST_PR_20261129'
DCL='breast_marker_native__dclgan_MIST_ER_20261203'
RUN_IDS={MIST_PR,DCL}|{f'breast_marker_native__implicitstainer_{d}_{m}_20261203'for d in ['MIST','IHC4BC']for m in ['ER','PR','Ki67']}
INPUT=Path(__file__).resolve().parent/'immutable_publication_inputs/breast_completed_curves.json'
INPUT_SHA='6f42591dd1a9872261e78d54989d5f2f6aa50e5adee49f19d873050a4e623ac1'


def require(value,message):
    if not value:raise ValueError(message)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def curves_from_history(text):
    """Same tag/axis/point convention as breast_campaign_results.merge_raw_history."""
    points={};last=0
    for line in text.splitlines():
        if not line.strip():continue
        row=json.loads(line);x=row.get('global_step',row.get('step',row.get('epoch')))
        require(type(x)in(int,float)and math.isfinite(x)and x>last,'Strict original production update axis required')
        last=x
        for group,prefix in [('train','train/'),('validation','val/')]:
            for key,value in row.get(group,{}).items():
                require(type(value)in(int,float)and math.isfinite(value),'Finite original production scalars required')
                if key!='samples':points.setdefault(prefix+key,{})[float(x)]=value
    require(points,'No recorded production curve points')
    return {tag:[[x,values[x]]for x in sorted(values)]for tag,values in points.items()}


def displayed(full):
    return {tag:(rows if len(rows)<=700 else[rows[int(i*(len(rows)-1)/699)]for i in range(700)])for tag,rows in full.items()}


def csv_bytes(full):
    stream=io.StringIO(newline='');writer=csv.writer(stream,lineterminator='\n')
    writer.writerow(['tag','step_or_epoch','value'])
    writer.writerows([tag,x,y]for tag,points in full.items()for x,y in points)
    return stream.getvalue().encode()


def load_input():
    require(INPUT_SHA is not None and INPUT.is_file()and not INPUT.is_symlink()and sha(INPUT)==INPUT_SHA,'Exact independently reviewed breast curve input required')
    value=json.loads(INPUT.read_text())
    require(value['schema']=='reviewed_eight_completed_breast_production_curves_v1'and set(value['runs'])==RUN_IDS and value['no_new_model_execution']is True,'Only exact eight qualified production histories may add curves')
    for rid,row in value['runs'].items():
        expected='16670497c605f09627369e45b50188ecd04951f9cb5f3fc2fa67ce611056c56d'if rid==MIST_PR else'7787aa239153d5234363f0af1537ea6bfb8646222f799e57b2ed34025526cb58'
        require(row['source_sha256']==expected and row['curve_axis']=='step'and row['production_only']is True,'Original source and native update axis required')
        require(hashlib.sha256(row['history_jsonl'].encode()).hexdigest()==row['history_sha256'],'Exact original production history bytes required')
        full=curves_from_history(row['history_jsonl'])
        require(row['curve_counts']=={tag:len(v)for tag,v in full.items()}and row['display_curves']==displayed(full),'Display points must be original recorded points with existing downsampling')
        require(hashlib.sha256(csv_bytes(full)).hexdigest()==row['csv_sha256'],'Full exact scalar CSV must match its original points')
    return value


def _identity(run,row):
    require(run.get('source_sha256')==row['source_sha256']and run.get('checkpoint_sha256')==row['checkpoint_sha256'],'Curve source and actual selected-checkpoint lineage must match the published record')
    require(run.get('marker')==row['marker']and run.get('datasets')==[row['dataset']]and run.get('model')==row['model'],'Exact dataset/marker/model required for production curves')
    require(run.get('native_adequacy_verified')is True and run.get('training_complete')is True and run.get('evaluation_complete')is True,'Production histories require the already independently qualified full training and evaluation')
    require(any(e.get('split')=='val'and e.get('rankable')is True and e.get('n')==row['full_validation_count']and e.get('checkpoint_sha256')==row['checkpoint_sha256']for e in run['evaluations']),'Actual complete selected VAL cohort must be present')


def integrate_run(run,workspace=None):
    if run.get('id')not in RUN_IDS:return run
    row=load_input()['runs'][run['id']];_identity(run,row)
    require(not run.get('curves')or run['curves']==row['display_curves'],'Previously published whole production curves must remain unchanged')
    out=copy.deepcopy(run)
    out.update(curves=copy.deepcopy(row['display_curves']),curve_counts=copy.deepcopy(row['curve_counts']),curve_axis='step',has_curves=True,
        curve_snapshot_utc=row['captured_utc'],curves_source_sha256=row['source_sha256'],
        curve_source=dict(file=row['raw_capture_file'],sha256=row['raw_capture_sha256'],history_sha256=row['history_sha256'],record=row['raw_history_record'],production_only=True),
        curve_scope='Exact original full-cohort production history; native update axis, raw scalar values, and original training/validation tags. Technical gates and private probes excluded.')
    evidence=dict(file='tools/immutable_publication_inputs/breast_completed_curves.json',sha256=INPUT_SHA,label='Reviewed original qualified production histories; complete scalar CSVs and recorded display points')
    if evidence not in out.setdefault('sources',[]):out['sources'].append(evidence)
    return out


def status_view(known,workspace=None):
    """Provide copied empty curve views only to execution-only producers."""
    out=copy.deepcopy(known);inputs=load_input()['runs']
    for rid in RUN_IDS&set(out):
        if not out[rid].get('curves'):continue
        row=inputs[rid];_identity(out[rid],row)
        require(out[rid]['curves']==row['display_curves'],'Status refresh must preserve every original curve point')
        out[rid]['curves']={}
    return out


def write_downloads(site):
    inputs=load_input()['runs'];folder=Path(site)/'dist/downloads';folder.mkdir(parents=True,exist_ok=True)
    outputs={}
    for rid,row in inputs.items():
        raw=csv_bytes(curves_from_history(row['history_jsonl']));path=folder/(rid+'_curves.csv')
        require(not path.exists()or path.read_bytes()==raw,'Existing full curve CSV must remain byte-identical')
        if not path.exists():path.write_bytes(raw)
        outputs[rid]=dict(file='downloads/'+path.name,sha256=row['csv_sha256'],rows=sum(row['curve_counts'].values()))
    return outputs


def integrate(data,workspace=None,site=None):
    require(RUN_IDS<=set(r['id']for r in data['runs']),'All eight exact qualified curve owners must exist')
    require(sum(r['id']in RUN_IDS for r in data['runs'])==8,'Each exact production curve owner must occur once')
    data['runs']=[integrate_run(run,workspace)for run in data['runs']]
    return dict(curve_run_ids=sorted(RUN_IDS),new_scientific_evaluations=0,downloads=write_downloads(site)if site is not None else{})
