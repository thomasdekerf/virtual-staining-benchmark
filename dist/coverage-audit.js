import {effectiveRankable} from './scientific-validity.js';
const escape = value => String(value ?? '').replace(/[&<>"']/g, character => ({
  '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
})[character]);
const integer = new Intl.NumberFormat('en-GB');
const number = value => integer.format(value);
const observationDate = new Intl.DateTimeFormat('en-GB', {
  day: 'numeric', month: 'short', year: 'numeric', hour: '2-digit', minute: '2-digit',
  timeZone: 'Europe/Brussels',
});

function inventoryByDataset(data) {
  return data.datasets.map(dataset => {
    const runs = data.runs.filter(run => run.datasets.includes(dataset.id));
    const tested = runs.filter(run => run.evaluations.some(result =>
      result.dataset === dataset.id && result.split === 'test' && effectiveRankable(run,result)));
    return {
      dataset, runs: runs.length, tested: tested.length, families: new Set(tested.map(run => run.model)).size,
      curves: runs.filter(run => run.has_curves).length,
      previews: runs.filter(run => run.image_count > 0).length,
      distributions: runs.filter(run => run.distribution_splits.length > 0).length,
    };
  });
}

function auditTable(label, headings, rows) {
  const wide = headings.length > 2;
  return `${wide ? '<p class="audit-scroll-note">Scroll within the table to see all columns.</p>' : ''}
    <div class="audit-table${wide ? '' : ' audit-table-compact'}" role="region" aria-label="${label}" tabindex="0"><table>
    <thead><tr>${headings.map(heading => `<th scope="col">${heading}</th>`).join('')}</tr></thead>
    <tbody>${rows.join('')}</tbody></table></div>`;
}

function renderRecent(data, audit) {
  const index = new Set(data.runs.map(run => run.id));
  const recent = audit.recent_runs;
  const pending = recent.additional_status_records.filter(row => !index.has(row.id));
  const datasetName = id => data.datasets.find(dataset => dataset.id === id)?.name ?? id;
  const rows = pending.map(row => {
    const minimum = row.reviewed_minimum_updates;
    const budget = minimum == null ? 'Decoder budget unverified'
      : row.observed_updates < minimum ? 'Below reviewed minimum' : 'Final qualification pending';
    const fields = row.report_full_splits
      ? `${number(row.split_fields.val)} validation · ${number(row.split_fields.test)} test`
      : 'Full report unavailable';
    return `<tr><th scope="row">${escape(row.variant)}<small>${escape(datasetName(row.dataset))}</small></th>
      <td class="number">${number(row.observed_updates)}</td>
      <td class="number">${minimum == null ? '—' : number(minimum)}</td>
      <td>${fields}</td><td><strong>${budget}</strong><small>${row.training_stopped ? 'Training stop recorded' : 'Training ongoing at capture'}</small></td></tr>`;
  });
  return `<section class="panel" aria-labelledby="audit-recent-heading">
    <div class="panel-head"><h2 id="audit-recent-heading">Recent runs awaiting score qualification</h2>
      <a href="data/coverage-audit.json" download>Download the evidence audit (JSON)</a></div>
    <p>The campaign review covered ${number(recent.reviewed)} recipes. Of the ${number(recent.status_eligible)} eligible for public status, ${number(recent.status_eligible - pending.length)} have benchmark records and ${number(pending.length)} are listed here. The other ${number(recent.outside_published_scope)} fall outside the published-method scope.</p>
    <p>The saved reports give split sizes. Rankings require a separately qualified evaluation of the selected checkpoint, including the reviewed training schedule and fresh validation patience.</p>
    ${rows.length ? auditTable('Recent run status records',
      ['Model and dataset', 'Observed updates', 'Reviewed minimum', 'Fields in saved report', 'Qualification'], rows)
      : '<p>All status-eligible recipes now have benchmark records.</p>'}
    <p class="page-note">Run metadata observed ${observationDate.format(new Date(audit.evidence_observed))} Brussels time.</p>
  </section>`;
}

function renderHemit(data, audit) {
  const decisions = audit.hemit.decisions.map(row => {
    const model = data.models.find(item => item.id === row.model);
    const status = row.status === 'INTEGRATION_PENDING' ? 'Integration pending' : 'Full published objective incompatible';
    return `<tr><th scope="row">${escape(model?.name ?? row.model)}</th><td><strong>${status}</strong><small>${escape(row.reason)}</small></td></tr>`;
  });
  return `<section class="panel" aria-labelledby="audit-hemit-heading"><h2 id="audit-hemit-heading">HEMIT catalogue review</h2>
    <p>The compatibility audit covers ${number(audit.hemit.catalogued)} paper-backed families, including these ${number(decisions.length)} later additions. The <a href="#/overview">research atlas</a> includes the original ${number(audit.hemit.original_review)} decisions and their run states.</p>
    ${auditTable('Additional HEMIT catalogue decisions', ['Model family', 'Decision'], decisions)}
    <p class="page-note">Compatibility reviewed ${observationDate.format(new Date(audit.hemit_reviewed))} Brussels time.</p>
  </section>`;
}

export async function renderCoverageAudit(main, data) {
  const records = data.runs.length;
  const evaluations = data.runs.flatMap(run => run.evaluations);
  const ranked = data.runs.reduce((sum,run)=>sum+run.evaluations.filter(result=>effectiveRankable(run,result)).length,0);
  const rows = inventoryByDataset(data).map(row =>
    `<tr><th scope="row"><a href="#/benchmark?dataset=${encodeURIComponent(row.dataset.id)}">${escape(row.dataset.name)}</a></th>
      ${['runs', 'tested', 'families', 'curves', 'previews', 'distributions'].map(key =>
        `<td class="number">${number(row[key])}</td>`).join('')}</tr>`);
  const deferred = data.deferred_datasets?.map(row => escape(row.dataset)).join(', ');
  main.innerHTML = `<div class="coverage-audit">
    <header class="intro"><div><h1>Run and data coverage</h1><p>Check which datasets have held-out scores, training histories, run previews and tile-level distributions.</p></div>
      <p class="snapshot">Benchmark snapshot<br>${observationDate.format(new Date(data.snapshot))} Brussels time</p></header>
    <section class="panel" aria-labelledby="audit-inventory-heading">
      <div class="panel-head"><h2 id="audit-inventory-heading">Published inventory</h2><a href="downloads/results.csv" download>Download results (CSV)</a></div>
      <dl class="audit-totals">${[[records, 'Run records'], [evaluations.length, 'Evaluation records'], [ranked, 'Ranked evaluations'], [data.datasets.length, 'Active datasets']].map(([value, label]) =>
        `<div><dt>${label}</dt><dd>${number(value)}</dd></div>`).join('')}</dl>
      ${auditTable('Published runs and data by dataset',
        ['Dataset', 'Run records', 'Runs with held-out scores', 'Families with held-out scores', 'Runs with curves', 'Runs with previews', 'Runs with tile distributions'],
        rows)}
      <p class="page-note">Pooled runs can appear on several dataset rows. Preview and distribution columns count assets on run pages. Visit the <a href="#/gallery">Tissue Gallery</a> for matched field comparisons.</p>
      ${deferred ? `<p class="page-note">Deferred dataset: ${deferred}.</p>` : ''}
    </section>
    <div id="coverage-audit-evidence"><p class="loading" role="status">Loading the evidence audit…</p></div>
  </div>`;
  const evidence = main.querySelector('#coverage-audit-evidence');
  try {
    const response = await fetch('data/coverage-audit.json', {cache: 'no-store'});
    if (!response.ok) throw new Error('Coverage audit unavailable');
    const audit = await response.json();
    if (audit.schema !== 'virtual-staining-coverage-audit-v1') throw new Error('Unknown coverage audit schema');
    evidence.innerHTML = renderRecent(data, audit) + renderHemit(data, audit);
  } catch {
    evidence.innerHTML = '<p class="callout" role="status">The supplementary evidence audit could not load. The published inventory is available above.</p>';
  }
}
