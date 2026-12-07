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
  assert.match(html,/No new training has started/);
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
