import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import vm from 'node:vm';
import test from 'node:test';

const source=readFileSync(fileURLToPath(new URL('../dist/overview.js',import.meta.url)),'utf8');
const match=source.match(/function localEvaluations\(data\)\{[\s\S]*?\n\}\nfunction gpuActivity/);
assert.ok(match,'Local evaluation renderer exists');
const renderer=match[0].replace(/\nfunction gpuActivity$/,'');
const esc=value=>String(value??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
function render(data){return vm.runInNewContext(renderer+'\nlocalEvaluations(data)',{data,esc,number:value=>Number(value).toLocaleString('en-GB')});}

test('workstation evaluations retain native counts and are separate from H200 training',()=>{
  const packet=JSON.parse(readFileSync(fileURLToPath(new URL('../dist/data/local-evaluation-activity.json',import.meta.url)),'utf8'));
  assert.equal(packet.runs.length,4);
  assert.ok(packet.runs.filter(row=>row.status==='running').length<=1);
  const html=render({local_evaluation_activity:packet});
  assert.match(html,/These evaluations required no additional training/);
  assert.match(html,/separate from the H200 cluster allocation/);
  for(const row of packet.runs){
    assert.equal(row.evaluation_crop,256);
    assert.equal(row.val.expected,12402);
    assert.equal(row.test.expected,10952);
    assert.ok(html.includes('href="#/run/'+encodeURIComponent(row.run_id)+'"'));
    assert.ok(html.includes('data-local-evaluation-run="'+row.run_id+'"'));
  }
});

test('missing local evidence creates no running-work claim',()=>{
  assert.equal(render({}),'');
  assert.equal(render({local_evaluation_activity:{runs:[]}}),'');
});

test('verified completion shows four completed core evaluations with optional work separate',()=>{
  const packet=JSON.parse(readFileSync(fileURLToPath(new URL('../dist/data/local-evaluation-activity.json',import.meta.url)),'utf8'));
  packet.full_core_results_published=true;
  packet.remaining_estimate_hours=0;
  packet.runs.forEach(row=>{row.status='complete';row.val.processed=row.val.expected;row.test.processed=row.test.expected;});
  const html=render({local_evaluation_activity:packet});
  assert.match(html,/0 running · 0 queued · 4 complete/);
  assert.match(html,/All four full validation\/test core results are verified and published/);
  assert.match(html,/Additional literature metrics remain separate and incomplete/);
  assert.equal((html.match(/Evaluation complete/g)||[]).length,4);
  assert.doesNotMatch(html,/Evaluating held-out crops|Queued for evaluation/);
});
