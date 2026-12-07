import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';
import {evaluationHeld,effectiveRankable} from '../dist/scientific-validity.js';
import {buildProfileCohorts} from '../dist/profile-data.js';
import {cohortRows} from '../dist/data-laboratory.js';

const index=JSON.parse(readFileSync(new URL('../dist/data/index.json',import.meta.url),'utf8'));

test('all reviewed mixed-direction endpoints are excluded without changing original rankability or scores',()=>{
  const before=JSON.stringify(index);
  let held=0,cleanPooled=0;
  for(const run of index.runs)for(const e of run.evaluations){
    if(evaluationHeld(run,e)){
      held++;
      assert.equal(e.dataset,'MIST');assert.equal(e.marker,'ER');
      assert.equal(effectiveRankable(run,e),false);
      assert.ok(Object.keys(e.metrics).length);
    }else if(run.scientific_hold?.active&&e.dataset==='IHC4BC'&&e.rankable){
      cleanPooled++;assert.equal(effectiveRankable(run,e),true);
    }
  }
  assert.equal(held,56);assert.equal(cleanPooled,20);
  assert.equal(JSON.stringify(index),before);
});

test('radar and scatter cannot construct a mixed-direction MIST ER comparison',()=>{
  assert.ok(buildProfileCohorts(index).every(group=>group.dataset!=='MIST'||group.marker!=='ER'));
  assert.deepEqual(cohortRows(index,{dataset:'MIST',marker:'ER'}),[]);
  assert.ok(cohortRows(index,{dataset:'MIST',marker:'PR'}).length>0);
});

test('a different proof, endpoint, marker or manifest cannot inherit the exact scientific hold',()=>{
  const run=index.runs.find(r=>r.evaluations.some(e=>evaluationHeld(r,e)));
  const e=run.evaluations.find(e=>evaluationHeld(run,e));
  for(const mutate of [r=>r.scientific_hold.proof_sha256='0'.repeat(64),
    r=>r.scientific_hold.evaluation_ids=[],r=>r.scientific_hold.active=false]){
    const changed=structuredClone(run);mutate(changed);
    assert.equal(evaluationHeld(changed,e),false);
  }
  for(const patch of [{id:'unreviewed'}, {dataset:'IHC4BC'}, {marker:'PR'}, {manifest_sha256:'0'.repeat(64)}]){
    assert.equal(evaluationHeld(run,{...e,...patch}),false);
  }
});

test('completed historical campaign reports display as blocked without changing source progress records',()=>{
  const data=JSON.parse(readFileSync(new URL('../dist/data/visual-summary.json',import.meta.url),'utf8'));
  const source=readFileSync(new URL('../dist/overview.js',import.meta.url),'utf8');
  const renderer=source.match(/function breastMarkerExpansion\(data\)\{[\s\S]*?\n\}\nfunction scientificValidityNotice/)[0].replace(/\nfunction scientificValidityNotice$/,'');
  const before=JSON.stringify(data.breast_marker_expansion);
  const esc=value=>String(value??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
  const html=vm.runInNewContext(renderer+'\nbreastMarkerExpansion(data)',{data,esc,number:value=>Number(value).toLocaleString('en-GB'),pendingReason:value=>value});
  const held=new Set(data.scientific_holds.mist_er_mixed_direction_v1.affected_run_ids);
  const completed=data.breast_marker_expansion.rows.filter(row=>held.has(row.run_id)&&row.status==='evaluated');
  assert.ok(completed.length>0);
  for(const row of completed){
    assert.ok(html.includes('data-breast-marker-run="'+row.run_id+'" data-breast-marker-status="scientific_hold"'));
  }
  assert.match(html,/Blocked: dataset direction/);
  assert.match(html,/blocked historical reports/);
  assert.equal(JSON.stringify(data.breast_marker_expansion),before);
});
