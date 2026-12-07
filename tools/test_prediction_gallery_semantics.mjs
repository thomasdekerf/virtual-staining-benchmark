// A gallery comparison must keep tissue field, selected run/checkpoint and
// chemical reference identities together, including when an image is missing.
import test from 'node:test';
import assert from 'node:assert/strict';
import {matchedPredictions, chooseGalleryField, recoveredLegacyPredictionMatches,gallerySelectedPosition} from '../dist/prediction-gallery.js';
import {readFileSync} from 'node:fs';

const digest = letter => letter.repeat(64);
const model = (id='first') => ({id, name:id, run_id:'run-'+id,
  checkpoint_sha256:digest(id==='first'?'a':'b')});
const prediction = (id='first', overrides={}) => ({model:id,
  run_id:'run-'+id, field_id:'test-0', target_sha256:digest('c'), input_sha256:digest('e'),
  checkpoint_sha256:digest(id==='first'?'a':'b'), sha256:digest('d'),
  url:'assets/gallery/'+id+'.png', available:true, ...overrides});
const field = (predictions=[prediction()], overrides={}) => ({id:'test-0',index:0,
  input:{url:'assets/gallery/input.png',sha256:digest('e'),available:true},
  target:{url:'assets/gallery/target.png',sha256:digest('c')},predictions,...overrides});
const dataset = (models=[model(),model('second')], fields=[]) => ({id:'BCI',models,fields});

function nativeORION(){
  const gallery=JSON.parse(readFileSync(new URL('../dist/data/prediction-gallery.json',import.meta.url)));
  const proof=JSON.parse(readFileSync(new URL('./immutable_publication_inputs/orion_gallery_inputs.json',import.meta.url)));
  const scope=gallery.datasets.find(d=>d.id==='orion'),current=scope.fields[0],verified=proof.fields[current.id];
  current.input=verified.input;current.source_id=verified.source_id;
  const prediction=current.predictions.find(p=>p.available),model=scope.models.find(m=>m.id===prediction.model);
  return {scope,current,prediction,model};
}

test('recovered native ORION input retains exact cached predictions by original field, without a conditioned-tensor hash claim',()=>{
  const {scope,current,prediction,model}=nativeORION();
  assert.equal(prediction.input_sha256,null);
  assert.equal(recoveredLegacyPredictionMatches(scope,current,model,prediction),true);
  assert.equal(matchedPredictions(scope,current).find(r=>r.model.id===model.id).available,true);
});

test('all76 original cached ORION predictions remain visible after native inputs are recovered',()=>{
  const gallery=JSON.parse(readFileSync(new URL('../dist/data/prediction-gallery.json',import.meta.url)));
  const proof=JSON.parse(readFileSync(new URL('./immutable_publication_inputs/orion_gallery_inputs.json',import.meta.url)));
  const scope=gallery.datasets.find(d=>d.id==='orion');let count=0;
  for(const field of scope.fields){field.input=proof.fields[field.id].input;field.source_id=proof.fields[field.id].source_id;const expected=field.predictions.filter(p=>p.available!==false&&p.url).length;const actual=matchedPredictions(scope,field).filter(p=>p.available).length;assert.equal(actual,expected);count+=actual;}
  assert.equal(count,76);
});

test('a native preview array must match every approved original field index',()=>{
  const {scope,current}=nativeORION(),prediction=current.predictions.find(p=>p.available&&Array.isArray(p.cache_identity_proof?.preview_indices)),model=scope.models.find(m=>m.id===prediction.model);
  assert.equal(recoveredLegacyPredictionMatches(scope,current,model,prediction),true);
  prediction.cache_identity_proof.preview_indices[0]=999;
  assert.equal(recoveredLegacyPredictionMatches(scope,current,model,prediction),false);
  assert.equal(matchedPredictions(scope,current).find(r=>r.model.id===model.id).available,false);
});

test('recovered ORION proof cannot admit another field, run, checkpoint, reference, image or cache identity',()=>{
  const changes=[
    ({prediction})=>prediction.field_id='foreign',({prediction})=>prediction.run_id='foreign',
    ({prediction})=>prediction.checkpoint_sha256=digest('f'),({prediction})=>prediction.target_sha256=digest('f'),
    ({prediction})=>prediction.sha256=digest('f'),({prediction})=>prediction.pixels_sha256=digest('f'),
    ({prediction})=>prediction.cache_identity_proof.test_index=9,
    ({prediction})=>prediction.cache_identity_proof.manifest_sha256=digest('f'),
    ({prediction})=>prediction.cache_identity_proof.ordered_identity_rows_sha256=digest('f'),
    ({prediction})=>prediction.cache_identity_proof.selected_evaluation_sha256=digest('f'),
    ({prediction})=>prediction.cache_identity_proof.source_panel_sha256=digest('f'),
    ({prediction})=>prediction.cache_identity_proof.target_path='foreign',
    ({prediction})=>delete prediction.input_sha256,({prediction})=>prediction.input_sha256=digest('f'),
    ({scope})=>scope.id='BCI',({current})=>current.index=1,
    ({current})=>current.input.recovery_profile='foreign',({current})=>current.input.sha256=digest('f'),
    ({current})=>current.input.recovered_legacy_prediction_bindings=[]];
  for(const change of changes){const value=nativeORION();change(value);assert.equal(recoveredLegacyPredictionMatches(value.scope,value.current,value.model,value.prediction),false);assert.equal(matchedPredictions(value.scope,value.current).find(r=>r.model.id===value.model.id).available,false);}
});

test('gallery only offers an exactly bound selected-checkpoint prediction', () => {
  const [first,second]=matchedPredictions(dataset(),field());
  assert.equal(first.available,true);
  assert.equal(first.model.id,'first');
  assert.equal(first.prediction.field_id,'test-0');
  assert.equal(second.available,false);
  assert.equal(second.prediction,undefined);
});

for(const [key,value,reason] of [
  ['field_id','test-1','tissue field'],
  ['run_id','different-run','training run'],
  ['checkpoint_sha256',digest('f'),'checkpoint'],
  ['target_sha256',digest('e'),'reference'],
  ['input_sha256',digest('f'),'input'],
]) test('gallery rejects a prediction bound to another '+key, () => {
  const [row]=matchedPredictions(dataset(),field([prediction('first',{[key]:value})]));
  assert.equal(row.available,false);
  assert.match(row.reason,new RegExp(reason));
});

for(const key of ['field_id','run_id','checkpoint_sha256','target_sha256','input_sha256'])
  test('gallery rejects a prediction with missing '+key+' identity', () => {
    const image=prediction();delete image[key];
    assert.equal(matchedPredictions(dataset(),field([image]))[0].available,false);
  });

test('gallery rejects duplicate model predictions within one field', () => {
  assert.throws(()=>matchedPredictions(dataset(),field([prediction(),prediction()])),/Duplicate/);
});

test('a missing model never borrows another model or another field image', () => {
  const current=field([prediction('second')]);
  const another=field([prediction()],{id:'test-1',index:1});
  const scope=dataset(undefined,[current,another]);
  const [missing,available]=matchedPredictions(scope,current);
  assert.equal(missing.model.id,'first');
  assert.equal(missing.available,false);
  assert.equal(missing.prediction,undefined);
  assert.equal(available.model.id,'second');
  assert.equal(available.available,true);
});

test('explicit unavailable status and its recorded reason take precedence over a URL', () => {
  const [row]=matchedPredictions(dataset(),field([prediction('first',{
    available:false,reason:'Original selected checkpoint retired to archive.'})]));
  assert.equal(row.available,false);
  assert.equal(row.reason,'Original selected checkpoint retired to archive.');
});

test('field selection uses an exact identity and supports an empty cohort', () => {
  const first=field(),second=field([],{id:'test-1',index:1});
  const scope=dataset(undefined,[first,second]);
  assert.equal(chooseGalleryField(scope,'test-1'),second);
  assert.equal(chooseGalleryField(scope,'test-0'),first);
  assert.equal(chooseGalleryField(scope,null),first);
  assert.equal(chooseGalleryField(dataset(),null),null);
});

test('selected epochs and actual updates retain their original units',()=>{
 assert.equal(gallerySelectedPosition({selected_step:161000,selected_epoch_display:12}),'Selected update 161,000');
 assert.equal(gallerySelectedPosition({selected_step:null,selected_epoch_display:18}),'Selected epoch 18');
 assert.equal(gallerySelectedPosition({selected_step:0}),'Selected update 0');
 assert.equal(gallerySelectedPosition({}),'');
});
