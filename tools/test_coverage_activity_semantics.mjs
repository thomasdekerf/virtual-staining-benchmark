import test from 'node:test';
import assert from 'node:assert/strict';
import {cellStyle, hasActivity} from '../dist/coverage-state.js';

test('scored blue and an actual activity mark coexist for continuations',()=>{
  const cell={runs:2,evaluated_runs:1,active_runs:1,pending_score_runs:1};
  assert.equal(cellStyle(cell),'scored');assert.equal(hasActivity(cell),true);
});
test('queued unscored work is orange; completed unverified scores are explicit',()=>{
  assert.equal(cellStyle({runs:1,active_runs:1}),'active');
  assert.equal(cellStyle({runs:1,active_runs:0,pending_score_runs:1}),'active');
  assert.equal(hasActivity({runs:1,pending_score_runs:1}),false);
});
test('diagnosis reason text never fabricates activity',()=>{
  const cell={runs:1,evaluated_runs:0,active_runs:0,status:'Failed / diagnosis pending'};
  assert.equal(cellStyle(cell),'recorded');assert.equal(hasActivity(cell),false);
  assert.equal(cellStyle({runs:0,status:'untrained'}),'absent');
  assert.equal(cellStyle({runs:0,status:'blocked'}),'blocked');
});
