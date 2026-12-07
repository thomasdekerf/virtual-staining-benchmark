// View-only exclusion of source-typed mixed-direction benchmark comparisons.
const code='mist_er_mixed_direction_v1';
const proof='dc38d286aa23649176415347a17cb2226f26a4b1b1ee58fcd6c1848a715f5c52';

export function heldExperimentComparison(row,hold){
  if(hold?.active!==true||hold.code!==code||hold.proof_sha256!==proof||
    !hold.scopes?.some(scope=>scope.dataset==='MIST'&&scope.marker==='ER'))return false;
  const dataset=row.dataset??row.cohort,marker=row.marker??row.target;
  if(dataset!=='MIST'||marker!=='ER')return false;
  // Literature-only references have no local benchmark result to quarantine.
  return row.benchmark!=null||row.benchmark_value!=null||Object.keys(row).some(key=>
    /^(baseline_|pooled_|delta_)/.test(key)&&row[key]!=null);
}

export function experimentGroupView(group,hold){
  const blocked=group.rows.filter(row=>heldExperimentComparison(row,hold));
  if(!blocked.length)return group;
  const columns=group.columns.map(column=>({...column,
    label:column.key==='outcome'?'Archived comparison status':
      /^(gap$|absolute_gap$|delta_)/.test(column.key)?column.label+' (archived; invalid comparison)':column.label}));
  columns.push({key:'comparison_status',label:'Scientific validity',type:'text',role:'context'});
  return {...group,rows:group.rows.filter(row=>!heldExperimentComparison(row,hold)),
    description:(group.rows.length-blocked.length)+' active source records. '+blocked.length+
      ' mixed-direction MIST/ER benchmark comparisons are excluded from plots and outcome claims. Their historical values and original source description remain in the diagnostic archive below.',
    diagnosticArchive:{originalDescription:group.description,columns,
      rows:blocked.map(row=>({...row,...(Object.hasOwn(row,'outcome')?{outcome:'Blocked diagnostic; comparison invalid'}:{}),
        comparison_status:'Blocked MIST/ER: mixed stain direction; diagnostic only'}))}};
}

export function experimentView(experiment,hold){
  const groups=experiment.groups.map(group=>experimentGroupView(group,hold));
  const blocked=groups.reduce((sum,group)=>sum+(group.diagnosticArchive?.rows.length||0),0);
  if(!blocked)return experiment;
  return {...experiment,groups,originalSummary:experiment.summary,
    summary:'Active comparison views exclude '+blocked+' source records affected by the MIST/ER direction hold. Original study summaries and blocked measurements are retained only as historical diagnostic evidence.'};
}
