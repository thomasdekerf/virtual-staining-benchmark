import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';

const source=readFileSync(new URL('../dist/overview.js',import.meta.url),'utf8');
const match=source.match(/function recoveredBreastGallery\(data\)\{[\s\S]*?\n\}\nfunction localEvaluations/);
assert.ok(match);
const renderer=match[0].replace(/\nfunction localEvaluations$/,'');
const esc=value=>String(value??'').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;');
const render=data=>vm.runInNewContext(renderer+'\nrecoveredBreastGallery(data)',{data,esc,number:value=>Number(value).toLocaleString('en-GB')});

test('recovered breast images link exact dataset and marker panels without claiming new training',()=>{
  const index=JSON.parse(readFileSync(new URL('../dist/data/index.json',import.meta.url),'utf8'));
  const audit=index.breast_gallery_recovery;
  assert.equal(audit.native_predictions,900);
  assert.equal(audit.comparison_prediction_images,800);
  assert.equal(audit.diagnostic_prediction_images,100);
  assert.equal(audit.selected_checkpoints,90);
  assert.equal(audit.new_marker_panels,6);
  assert.equal(index.datasets.length,8);
  assert.equal(index.native_bbdm_ihc_gallery.native_predictions,10);
  const html=render({breast_gallery_recovery:audit,native_bbdm_ihc_gallery:index.native_bbdm_ihc_gallery});
  assert.match(html,/810 comparison images. 100 blocked diagnostic images/);
  assert.match(html,/Recovered inference examples from existing models/);
  assert.match(html,/Blocked · diagnostic images only/);
  for(const panel of audit.panels){
    assert.ok(html.includes('href="#/gallery?dataset='+encodeURIComponent(panel.id)+'"'));
    assert.ok(html.includes(esc(panel.source_dataset_id)+' · '+esc(panel.marker)));
  }
});

test('no recorded recovery produces no invented image count',()=>{
  assert.equal(render({}),'');
  assert.equal(render({breast_gallery_recovery:{panels:[]}}),'');
});
