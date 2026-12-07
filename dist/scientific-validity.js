// A separate validity layer preserves the original scientific records.
const code='mist_er_mixed_direction_v1';
const proof='dc38d286aa23649176415347a17cb2226f26a4b1b1ee58fcd6c1848a715f5c52';
const manifests=new Set([
  '3d3941bf30eb2f07dc26cc76e12dc74beb9a13a740d49e43c7fc2534ad330021',
  '195bacb783197b2f028ff880a031f399234982b267e9356d7b9003ffcf75ab92',
  '65e412bfc1f5fd841964ef44d09074ab373f66ac22647d7604f360f1479a6b07',
]);

export function evaluationHeld(run,evaluation){
  const hold=run?.scientific_hold;
  return Boolean(evaluation&&hold?.active===true&&hold.code===code&&hold.proof_sha256===proof&&
    hold.evaluation_ids?.includes(evaluation.id)&&evaluation.dataset==='MIST'&&
    (evaluation.marker??run.marker)==='ER'&&manifests.has(evaluation.manifest_sha256));
}

export function effectiveRankable(run,evaluation){
  return Boolean(evaluation?.rankable&&!evaluationHeld(run,evaluation));
}
