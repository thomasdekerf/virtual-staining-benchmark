import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import test from 'node:test';
import {heldExperimentComparison,experimentGroupView,experimentView} from '../dist/experiment-validity.js';
const feed=JSON.parse(readFileSync(new URL('../dist/data/experiment-results.json',import.meta.url),'utf8'));
const index=JSON.parse(readFileSync(new URL('../dist/data/index.json',import.meta.url),'utf8'));
const hold=index.scientific_holds.mist_er_mixed_direction_v1;

test('32 typed mixed-direction comparison rows cannot enter active experiment plots or outcomes',()=>{
 const counts={};
 for(const source of feed.experiments){
  const view=experimentView(source,hold);
  for(const group of view.groups){
   assert.ok(group.rows.every(row=>!heldExperimentComparison(row,hold)));
   if(group.diagnosticArchive)counts[group.id]=group.diagnosticArchive.rows.length;
  }
 }
 assert.deepEqual(counts,{'literature-ssim':10,'literature-psnr':6,'literature-lpips':6,'marker-pooling':10});
});

test('quarantine never mutates the original feed or numeric diagnostic measurements',()=>{
 const before=JSON.stringify(feed);
 for(const source of feed.experiments){
  const view=experimentView(source,hold);
  for(const group of view.groups){
   const original=source.groups.find(g=>g.id===group.id);
   const blocked=original.rows.filter(row=>heldExperimentComparison(row,hold));
   blocked.forEach((row,i)=>{
    const archived=group.diagnosticArchive.rows[i];
    for(const[key,value]of Object.entries(row))if(key!=='outcome')assert.deepEqual(archived[key],value);
    if(Object.hasOwn(row,'outcome'))assert.equal(archived.outcome,'Blocked diagnostic; comparison invalid');
    assert.match(archived.comparison_status,/diagnostic only/);
   });
  }
 }
 assert.equal(JSON.stringify(feed),before);
});

test('independent ER paper references and clean markers or datasets remain unchanged',()=>{
 const source=feed.experiments.find(e=>e.id===1).groups.find(g=>g.id==='additional-literature');
 assert.equal(experimentGroupView(source,hold),source);
 const references=source.rows.filter(r=>r.dataset==='MIST'&&r.target==='ER');assert.equal(references.length,4);
 assert.ok(references.every(row=>!heldExperimentComparison(row,hold)));
 for(const row of [{dataset:'IHC4BC',target:'ER',benchmark:.2},{cohort:'MIST',marker:'PR',baseline_lpips:.3},
  {dataset:'MIST',target:'HER2',benchmark:.2,method:'ER mentioned in unrelated text'}])assert.equal(heldExperimentComparison(row,hold),false);
});

test('only the exact reviewed active scope can quarantine typed comparison records',()=>{
 const row={dataset:'MIST',target:'ER',benchmark:.2};assert.equal(heldExperimentComparison(row,hold),true);
 for(const patch of [{active:false},{code:'foreign'},{proof_sha256:'0'.repeat(64)},{scopes:[{dataset:'IHC4BC',marker:'ER'}]}])
  assert.equal(heldExperimentComparison(row,{...hold,...patch}),false);
 assert.equal(heldExperimentComparison(row,null),false);
});

test('affected aggregate summaries become archival context while clean studies retain their summaries',()=>{
 for(const source of feed.experiments){
  const view=experimentView(source,hold);
  if([1,4].includes(source.id)){
   assert.equal(view.originalSummary,source.summary);assert.match(view.summary,/exclude.*source records/);
   assert.ok(!view.summary.includes('293 score pairs')&&!view.summary.includes('33 of 90'));
  }else assert.equal(view,source);
 }
});
