import test from 'node:test';
import assert from 'node:assert/strict';
import {restartActivity} from '../dist/training-restarts.js';

const snapshot = {
  observed_utc:'2026-12-10T08:30:00Z', unfinished_objectives:16,
  prepared_expansion_recipes:85,
  rows:[
    {model_name:'DCLGAN',dataset:'MIST',marker:'Ki67',status:'RUNNING',status_label:'Running',physical_gpus:1,world_size:4,verified_step:347208},
    {model_name:'HAT',dataset:'BCI',status:'PENDING',status_label:'Queued',physical_gpus:4,world_size:4,verified_step:76908},
    {model_name:'SHEAF',dataset:'HER2Match',status:'WAITING',status_label:'Waiting',physical_gpus:0,world_size:4,verified_step:397181},
  ]
};

test('GPU total counts allocated physical devices and excludes queued requests',()=>{
  const html=restartActivity(snapshot);
  assert.match(html,/1 running · 1 queued · 1 physical GPU allocated/);
  assert.match(html,/Queued GPUs are requested, not allocated/);
  assert.doesNotMatch(html,/5 physical GPUs|12 physical GPUs/);
});

test('restart metadata is escaped before it reaches the page',()=>{
  const html=restartActivity({...snapshot,rows:[{...snapshot.rows[0],note:'<script>unsafe</script>'}]});
  assert.ok(html.includes('&lt;script&gt;unsafe&lt;/script&gt;'));
  assert.ok(!html.includes('<script>unsafe</script>'));
});

test('absent restart metadata leaves the existing overview usable',()=>{
  assert.equal(restartActivity(null),'');
  assert.equal(restartActivity({rows:[]}),'');
});
