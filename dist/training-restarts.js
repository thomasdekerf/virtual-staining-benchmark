const esc = value => String(value ?? '').replace(/[&<>"']/g, x => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[x]));
const number = value => Number(value || 0).toLocaleString('en-GB');

export function restartActivity(snapshot) {
  if (!snapshot?.rows?.length) return '';
  const rows = snapshot.rows;
  const running = rows.filter(row => row.status === 'RUNNING');
  const queued = rows.filter(row => row.status === 'PENDING');
  const gpus = running.reduce((total,row) => total + row.physical_gpus, 0);
  const observed = new Date(snapshot.observed_utc).toLocaleString('en-GB', {
    timeZone:'Europe/Brussels', day:'numeric', month:'short', hour:'2-digit', minute:'2-digit'
  });
  return `<section class="visual-panel" id="training-restarts" aria-labelledby="restart-title">
    <div class="visual-panel-heading"><div><div class="eyebrow">Ubuntu + UA Tier-2 · ap_invilab</div>
      <h2 id="restart-title">Resuming the unfinished training</h2>
      <p>${number(running.length)} running · ${number(queued.length)} queued · ${number(gpus)} physical GPU${gpus===1?'':'s'} allocated to running jobs in this snapshot.</p>
    </div><a href="data/training-restarts.json" download>Download the restart snapshot</a></div>
    <div class="table-wrap"><table><caption class="sr-only">Training resumes across Ubuntu and Tier-2; process counts are separate from physical GPUs.</caption>
    <thead><tr><th>Model / dataset</th><th>Status</th><th>Destination</th><th class="number">Physical GPUs</th><th class="number">Verified update</th><th>Progress / queue</th></tr></thead>
    <tbody>${rows.map(row => `<tr><th scope="row">${esc(row.model_name)}<small>${esc(row.dataset)}${row.marker?' / '+esc(row.marker):''}</small></th>
      <td>${esc(row.status_label)}</td><td>${esc(row.destination)}${row.job_id?`<small>Job ${esc(row.job_id)}</small>`:''}</td>
      <td class="number">${row.physical_gpus?number(row.physical_gpus):'—'}${row.gpu_type?`<small>${esc(row.gpu_type)}</small>`:''}</td>
      <td class="number">${number(row.verified_step)}</td><td>${esc(row.note)}</td></tr>`).join('')}</tbody></table></div>
    <p class="visual-caption">Observed ${esc(observed)} Brussels time. Queued GPUs are requested, not allocated. Four native training processes can share fewer physical GPUs; only physical allocations enter the GPU total. Original batch sizes, optimizer states and validation stopping rules are retained.</p>
    <p class="visual-caption">${number(snapshot.unfinished_objectives)} existing unfinished objectives were audited. The ${number(snapshot.prepared_expansion_recipes)} clean prepared expansion recipes remain a separate backlog. This saved snapshot does not poll the machines.</p>
  </section>`;
}
