import {experimentView} from './experiment-validity.js';
const escapeHtml = value => String(value ?? '').replace(/[&<>"']/g, character =>
  ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[character]));
const count = value => value.toLocaleString('en-GB');
const feedPath = 'data/experiment-results.json';
const numberFormatters = new Map();
const groupStates = new Map();
let feedPromise;

function columnLabel(column) {
  return column.unit ? column.label + ' (' + column.unit + ')' : column.label;
}

function formatValue(value, column) {
  if (value == null) return '—';
  if (typeof value !== 'number') return String(value);
  const digits = column.digits ?? 3;
  if (!numberFormatters.has(digits)) {
    numberFormatters.set(digits, new Intl.NumberFormat('en-GB', {maximumFractionDigits: digits}));
  }
  return numberFormatters.get(digits).format(Object.is(value, -0) ? 0 : value);
}

function experimentHref(experiment, group) {
  return '#/experiments/' + experiment.id + (group ? '?group=' + encodeURIComponent(group.id) : '');
}

function isMetric(column) {
  return column.type === 'number' && column.role !== 'context';
}

function rowTitle(row, labelColumns, index) {
  return labelColumns.map(column => row[column.key] == null ? '' : formatValue(row[column.key], column))
    .filter(Boolean).join(' · ') || 'Record ' + (index + 1);
}

function getState(experiment, group, labelKeys) {
  const key = experiment.id + '/' + group.id;
  if (!groupStates.has(key)) {
    const metrics = group.columns.filter(isMetric);
    const context = group.columns.filter(column => !isMetric(column));
    groupStates.set(key, {
      columns: new Set([
        ...labelKeys.slice(0, 1),
        ...(group.defaultColumns ?? context.slice(0, 3).map(column => column.key)),
        ...(group.defaultMetrics ?? metrics.slice(0, 2).map(column => column.key))
      ]),
      selected: new Set(group.rows.map((_, index) => index)),
      filters: new Map(Object.entries(group.defaultFilters ?? {}).map(([key, value]) => [key, String(value)])),
      query: '',
      sort: '',
      order: 1,
      view: metrics.length ? 'chart' : 'table',
      page: 0
    });
  }
  return groupStates.get(key);
}

function matchesFilters(entry, state) {
  if ([...state.filters].some(([key, value]) => String(entry.row[key] ?? '') !== value)) return false;
  return entry.search.includes(state.query.trim().toLowerCase());
}

function compareRows(a, b, state) {
  if (!state.sort) return a.index - b.index;
  const left = a.row[state.sort];
  const right = b.row[state.sort];
  if (left == null || right == null) return Number(left == null) - Number(right == null) || a.index - b.index;
  const delta = typeof left === 'number' ? left - right : String(left).localeCompare(String(right), 'en', {numeric: true});
  return state.order * delta || a.index - b.index;
}

function csvCell(value) {
  if (value == null) return '';
  const text = typeof value === 'string' && /^[\s]*[=+@-]/.test(value) ? "'" + value : String(value);
  return /[",\r\n]/.test(text) ? '"' + text.replaceAll('"', '""') + '"' : text;
}

function saveCsv(columns, data, filename) {
  const records = [
    columns.map(columnLabel),
    ...data.map(({row}) => columns.map(column => row[column.key]))
  ];
  const url = URL.createObjectURL(new Blob(['\ufeff' + records.map(row => row.map(csvCell).join(',')).join('\r\n')], {type: 'text/csv;charset=utf-8'}));
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function renderTable(columns, rows, group) {
  return `<div class="experiment-table-wrap" role="region" aria-label="Results table" tabindex="0">
    <table class="experiment-table">
      <caption class="sr-only">${escapeHtml(group.title)}. A dash indicates a value is unavailable.</caption>
      <thead><tr>${columns.map(column => `<th scope="col" class="${column.type === 'number' ? 'number' : ''}">${escapeHtml(columnLabel(column))}</th>`).join('')}</tr></thead>
      <tbody>${rows.map(({row}) => `<tr>${columns.map((column, index) => {
        const tag = index === 0 ? 'th scope="row"' : 'td';
        const className = column.type === 'number' ? ' class="number"' : '';
        return `<${tag}${className}>${escapeHtml(formatValue(row[column.key], column))}</${index === 0 ? 'th' : 'td'}>`;
      }).join('')}</tr>`).join('')}</tbody>
    </table>
  </div>`;
}

function metricScale(rows, keys, zeroReference) {
  const values = rows.flatMap(({row}) => keys.map(key => row[key])).filter(Number.isFinite);
  if (values.length && zeroReference) values.push(0);
  return values.length ? [Math.min(...values), Math.max(...values)] : null;
}

function partitionRows(entries, scaleKey) {
  const partitions = new Map();
  for (const entry of entries) {
    const key = scaleKey ? entry.row[scaleKey] ?? 'Unspecified endpoint' : '';
    if (!partitions.has(key)) partitions.set(key, []);
    partitions.get(key).push(entry);
  }
  return partitions;
}

function renderChart(column, rows, scale, intervalKeys, zeroReference) {
  const heading = escapeHtml(columnLabel(column));
  const direction = column.direction === 'higher' ? 'Higher is better' : column.direction === 'lower' ? 'Lower is better' : '';
  const position = value => scale[0] === scale[1] ? 50 : 100 * (value - scale[0]) / (scale[1] - scale[0]);
  const zeroMark = scale && zeroReference ? `<b class="experiment-zero" style="--experiment-position:${position(0)}%"></b>` : '';
  return `<figure class="experiment-plot">
    <figcaption><strong>${heading}</strong>${direction ? `<span>${direction}</span>` : ''}${intervalKeys ? '<span>Lines show reported intervals</span>' : ''}${zeroReference ? '<span>Zero reference line</span>' : ''}</figcaption>
    ${scale ? `<div class="experiment-plot-axis" aria-hidden="true"><div>
      <span>${escapeHtml(formatValue(scale[0], column))}</span><span>${escapeHtml(formatValue(scale[1], column))}</span>
    </div></div>
    <ul class="experiment-plot-rows">${rows.map(({row, title}) => {
      const value = row[column.key];
      const available = Number.isFinite(value);
      const bounds = intervalKeys?.map(key => row[key]);
      const hasInterval = available && bounds?.every(Number.isFinite);
      const interval = hasInterval ? `<b class="experiment-interval" style="--experiment-position:${position(bounds[0])}%;--experiment-interval:${position(bounds[1]) - position(bounds[0])}%"></b>` : '';
      const marker = available ? `<i style="--experiment-position:${position(value)}%"></i>` : '';
      const intervalLabel = hasInterval ? ` · Interval ${bounds.map(bound => formatValue(bound, column)).join(' to ')}` : '';
      const accessibleInterval = hasInterval ? `<span class="sr-only">${escapeHtml(intervalLabel)}</span>` : '';
      return `<li><span class="experiment-plot-label">${escapeHtml(title)}</span><div class="experiment-track" aria-hidden="true">${zeroMark}${interval}${marker}</div><span class="experiment-value"${available ? ` title="${escapeHtml(String(value) + intervalLabel)}"` : ' aria-label="Unavailable"'}>${escapeHtml(formatValue(value, column))}${accessibleInterval}</span></li>`;
    }).join('')}</ul>` : '<p class="experiment-empty">No values recorded for this measurement.</p>'}
  </figure>`;
}

function renderPlots(group, rows, selectedMetrics, scales, scaleSpec) {
  const facets = [...partitionRows(rows, group.scaleBy)];
  const caption = group.scaleBy
    ? 'Scales are computed separately for each endpoint in its original units and stay fixed when rows are filtered.'
    : 'Each scale spans the full evidence set in its original units. The scale stays fixed when rows are filtered.';
  return `<p class="experiment-chart-caption">${caption}</p>${facets.map(([key, facetRows]) => {
    const units = new Set(facetRows.map(({row}) => row.unit).filter(Boolean));
    const unit = units.size === 1 ? ` · ${[...units][0]}` : '';
    const plots = selectedMetrics.map(column => renderChart(column, facetRows, scales.get(key).get(column.key),
      group.intervals?.[column.key], scaleSpec.get(column.key).zero));
    return `<div class="experiment-facet">${key ? `<h4>${escapeHtml(key + unit)}</h4>` : ''}<div class="experiment-plots">${plots.join('')}</div></div>`;
  }).join('')}`;
}

function checkboxColumns(columns, state, fixedKey) {
  return columns.map(column => `<label class="experiment-choice"><input type="checkbox" name="column" value="${escapeHtml(column.key)}"${state.columns.has(column.key) ? ' checked' : ''}${fixedKey === column.key ? ' disabled' : ''}><span>${escapeHtml(columnLabel(column))}${fixedKey === column.key ? ' (row label)' : ''}</span></label>`).join('');
}

function filterColumns(group) {
  if (group.filters) return group.filters.map(key => group.columns.find(column => column.key === key));
  return group.columns.filter(column => {
    if (isMetric(column)) return false;
    const values = new Set(group.rows.map(row => row[column.key]).filter(value => value != null && value !== ''));
    return values.size > 1 && values.size <= 12;
  }).slice(0, 3);
}

function filterControls(group, state) {
  return filterColumns(group).map(column => {
    const values = [...new Set(group.rows.map(row => row[column.key]).filter(value => value != null && value !== ''))];
    values.sort((a, b) => String(a).localeCompare(String(b), 'en', {numeric: true}));
    return `<label><span>${escapeHtml(column.label)}</span><select name="filter" aria-label="${escapeHtml(column.label)}" data-column="${escapeHtml(column.key)}">
      <option value="">All</option>
      ${values.map(value => `<option value="${escapeHtml(value)}"${state.filters.get(column.key) === String(value) ? ' selected' : ''}>${escapeHtml(formatValue(value, column))}</option>`).join('')}
    </select></label>`;
  }).join('');
}

function renderDiagnosticArchive(group){
  const archive=group.diagnosticArchive;
  if(!archive?.rows.length)return '';
  return `<details class="experiment-sources" data-experiment-diagnostics><summary>${count(archive.rows.length)} blocked MIST/ER records · historical diagnostics only</summary><p>These records do not enter active comparison plots, scales or reproduction outcomes. Numeric values are retained from the original source; archived gaps and pooling differences are invalid scientific comparisons.</p><p><strong>Original source description (includes blocked comparisons):</strong> ${escapeHtml(archive.originalDescription)}</p>${renderTable(archive.columns,archive.rows.map(row=>({row})),group)}<button type="button" class="experiment-download" data-diagnostic-download>Download blocked diagnostic records (CSV)</button><p>The complete original feed remains available through the JSON download above.</p></details>`;
}

function bindGroup(container, experiment, group) {
  const context = group.columns.filter(column => !isMetric(column));
  const metrics = group.columns.filter(isMetric);
  const labelKeys = group.rowLabels ?? context.slice(0, 3).map(column => column.key);
  const state = getState(experiment, group, labelKeys);
  const labelColumns = labelKeys.map(key => group.columns.find(column => column.key === key));
  const entries = group.rows.map((row, index) => ({
    row,
    index,
    title: rowTitle(row, labelColumns, index),
    search: group.columns.map(column => String(row[column.key] ?? '')).join(' ').toLowerCase()
  }));
  const fullPartitions = partitionRows(entries, group.scaleBy);
  const intervals = Object.entries(group.intervals ?? {});
  const scaleSpec = new Map(metrics.map(({key}) => {
    const interval = intervals.find(([estimate, bounds]) => estimate === key || bounds.includes(key));
    const estimate = interval?.[0] ?? key;
    const compared = group.sharedScales?.find(names => names.includes(estimate)) ?? [estimate];
    const keys = [...new Set(compared.flatMap(name => [name, ...(group.intervals?.[name] ?? [])]))];
    return [key, {keys, zero: keys.some(name => group.zeroReference?.includes(name))}];
  }));
  const scales = new Map([...fullPartitions].map(([key, rows]) =>
    [key, new Map([...scaleSpec].map(([metric, spec]) => [metric, metricScale(rows, spec.keys, spec.zero)]))]
  ));
  container.innerHTML = `
    <div class="experiment-group-heading"><h3>${escapeHtml(group.title)}</h3><p>${escapeHtml(group.description)}</p></div>
    <div class="experiment-controls">
      <div class="experiment-filters">
        <label><span>Find a row</span><input type="search" name="query" value="${escapeHtml(state.query)}" placeholder="Search this evidence set"></label>
        ${filterControls(group, state)}
      </div>
      <div class="experiment-pickers">
        ${metrics.length ? `<details class="experiment-picker"><summary>Measurements <span data-metric-count></span></summary><div class="experiment-choices">${checkboxColumns(metrics, state)}</div></details>` : ''}
        ${context.length ? `<details class="experiment-picker"><summary>Table columns <span data-column-count></span></summary><div class="experiment-choices">${checkboxColumns(context, state, labelKeys[0])}</div></details>` : ''}
        <details class="experiment-picker experiment-row-picker"><summary>Choose rows <span data-row-count></span></summary>
          <div class="experiment-selection-actions"><button type="button" data-select="true">Select matches</button><button type="button" data-select="false">Clear matches</button></div>
          <div class="experiment-choices" data-choices></div>
        </details>
      </div>
      <div class="experiment-display">
        <div class="experiment-view-switch" role="group" aria-label="Display">
          ${metrics.length ? '<button type="button" data-view="chart">Dot plots</button>' : ''}
          <button type="button" data-view="table">Table</button>
        </div>
        <div class="experiment-sort">
          <label><span>Sort by</span><select name="sort" aria-label="Sort by">
            <option value="">Source order</option>
            ${group.columns.map(column => `<option value="${escapeHtml(column.key)}"${state.sort === column.key ? ' selected' : ''}>${escapeHtml(column.label)}</option>`).join('')}
          </select></label>
          <button type="button" data-order></button>
        </div>
        <button type="button" data-reset>Reset</button>
        <button type="button" class="experiment-download" data-download>Download CSV</button>
      </div>
    </div>
    <div class="experiment-status" role="status" aria-live="polite"></div>
    <div data-results></div>
    <div class="experiment-pagination" hidden>
      <button type="button" data-page="-1">Previous</button><span data-page-count></span><button type="button" data-page="1">Next</button>
    </div>${renderDiagnosticArchive(group)}`;
  const find = selector => container.querySelector(selector);
  const results = find('[data-results]');
  const choices = find('[data-choices]');
  const status = find('.experiment-status');
  const pagination = find('.experiment-pagination');
  const orderButton = find('[data-order]');
  const download = find('[data-download]');
  const viewButtons = [...container.querySelectorAll('[data-view]')];
  let matches, displayed, visibleColumns;

  function drawChoices() {
    choices.innerHTML = matches.map(({index, title}) => `<label class="experiment-choice"><input type="checkbox" name="row" value="${index}"${state.selected.has(index) ? ' checked' : ''}><span>${escapeHtml(title)}</span></label>`).join('')
      || '<p class="experiment-empty">No rows match these filters.</p>';
    container.querySelectorAll('[data-select]').forEach(button => { button.disabled = !matches.length; });
  }

  function drawResults(updateMatches = false) {
    if (updateMatches) {
      matches = entries.filter(entry => matchesFilters(entry, state));
      drawChoices();
    }
    displayed = matches.filter(entry => state.selected.has(entry.index)).sort((a, b) => compareRows(a, b, state));
    const selectedMetrics = metrics.filter(column => state.columns.has(column.key));
    const selectedContext = context.filter(column => state.columns.has(column.key));
    visibleColumns = group.columns.filter(column => state.columns.has(column.key));
    if (metrics.length) find('[data-metric-count]').textContent = selectedMetrics.length + '/' + metrics.length;
    if (context.length) find('[data-column-count]').textContent = selectedContext.length + '/' + context.length;
    find('[data-row-count]').textContent = count(displayed.length) + '/' + count(matches.length);
    orderButton.disabled = !state.sort;
    orderButton.textContent = state.order === 1 ? 'Ascending' : 'Descending';
    download.disabled = !displayed.length || !visibleColumns.length;
    viewButtons.forEach(button => { button.setAttribute('aria-pressed', String(button.dataset.view === state.view)); });
    const pageSize = state.view === 'chart' ? 12 : 25;
    const pages = Math.ceil(displayed.length / pageSize);
    state.page = Math.min(state.page, Math.max(0, pages - 1));
    const start = state.page * pageSize;
    const rows = displayed.slice(start, start + pageSize);
    const range = rows.length ? ' · Showing ' + count(start + 1) + '–' + count(start + rows.length) : '';
    status.textContent = count(displayed.length) + ' selected · ' + count(matches.length) + ' matching · ' + count(entries.length) + ' total' + range;
    pagination.hidden = pages < 2;
    find('[data-page="-1"]').disabled = state.page === 0;
    find('[data-page="1"]').disabled = state.page >= pages - 1;
    find('[data-page-count]').textContent = 'Page ' + count(state.page + 1) + ' of ' + count(pages);
    if (!matches.length) {
      results.innerHTML = '<p class="experiment-empty">No rows match these filters.</p>';
    } else if (!rows.length) {
      results.innerHTML = '<p class="experiment-empty">Choose at least one matching row to display.</p>';
    } else if (state.view === 'table') {
      results.innerHTML = visibleColumns.length ? renderTable(visibleColumns, rows, group) : '<p class="experiment-empty">Choose columns to display in the table.</p>';
    } else {
      results.innerHTML = selectedMetrics.length
        ? renderPlots(group, rows, selectedMetrics, scales, scaleSpec)
        : '<p class="experiment-empty">Choose at least one measurement to plot.</p>';
    }
  }

  function refresh(updateMatches = false) {
    state.page = 0;
    drawResults(updateMatches);
  }

  container.addEventListener('input', event => {
    if (event.target.name !== 'query') return;
    state.query = event.target.value;
    refresh(true);
  });

  container.addEventListener('change', event => {
    const {name, value, checked, dataset} = event.target;
    if (name === 'filter') {
      if (value) state.filters.set(dataset.column, value);
      else state.filters.delete(dataset.column);
      refresh(true);
    } else if (name === 'column') {
      if (checked) state.columns.add(value);
      else state.columns.delete(value);
      refresh();
    } else if (name === 'row') {
      if (checked) state.selected.add(Number(value));
      else state.selected.delete(Number(value));
      refresh();
    } else if (name === 'sort') {
      state.sort = value;
      state.order = group.columns.find(column => column.key === value)?.direction === 'higher' ? -1 : 1;
      refresh();
    }
  });

  container.addEventListener('click', event => {
    const button = event.target.closest('button');
    if (!button) return;
    const {view, page, select} = button.dataset;
    if (view) {
      state.view = view;
      refresh();
    } else if (page) {
      state.page += Number(page);
      drawResults();
      if (button.disabled) find(`[data-page="${-Number(page)}"]`).focus({preventScroll: true});
      status.scrollIntoView({block: 'nearest'});
    } else if (select) {
      matches.forEach(({index}) => {
        if (select === 'true') state.selected.add(index);
        else state.selected.delete(index);
      });
      refresh(true);
    } else if (button === orderButton) {
      state.order *= -1;
      refresh();
    } else if (button === download) {
      const keys = new Set(visibleColumns.map(column => column.key));
      if (state.view === 'chart') {
        if (group.scaleBy) {
          keys.add(group.scaleBy);
          keys.add('unit');
        }
        intervals.forEach(([estimate, bounds]) => {
          if (keys.has(estimate)) bounds.forEach(key => keys.add(key));
        });
      }
      const csvColumns = group.columns.filter(column => keys.has(column.key));
      saveCsv(csvColumns, displayed, 'experiment-' + experiment.id + '-' + group.id + '.csv');
    } else if (button.hasAttribute('data-diagnostic-download')) {
      const archive=group.diagnosticArchive;
      saveCsv(archive.columns,archive.rows.map(row=>({row})), 'experiment-'+experiment.id+'-'+group.id+'-blocked-diagnostics.csv');
    } else if (button.hasAttribute('data-reset')) {
      groupStates.delete(experiment.id + '/' + group.id);
      const replacement = container.cloneNode(false);
      container.replaceWith(replacement);
      bindGroup(replacement, experiment, group);
      replacement.querySelector('[data-reset]').focus({preventScroll: true});
    }
  });
  drawResults(true);
}

function renderSources(experiment) {
  const notes = experiment.notes ?? [];
  const sources = experiment.sources ?? [];
  if (!notes.length && !sources.length) return '';
  return `<details class="experiment-sources"><summary>Protocol notes and sources</summary>
    ${notes.length ? `<ul>${notes.map(note => `<li>${escapeHtml(note)}</li>`).join('')}</ul>` : ''}
    ${sources.length ? `<h3>Source records</h3><ul>${sources.map(({label, url, path}) => {
      const citation = url?.startsWith('https://') ? `<a href="${escapeHtml(url)}" rel="noopener">${escapeHtml(label)}</a>` : escapeHtml(label);
      return `<li>${citation}${path ? ` <code>${escapeHtml(path)}</code>` : ''}</li>`;
    }).join('')}</ul>` : ''}
  </details>`;
}

export async function renderExperimentExplorer(main, requestedExperiment, query, isCurrent, scientificHold=null) {
  main.innerHTML = '<div class="loading">Loading experiment results…</div>';
  if (!feedPromise) {
    feedPromise = fetch(feedPath, {cache: 'no-store'}).then(response => {
      if (!response.ok) throw new Error('Experiment evidence could not be loaded. Reload to try again.');
      return response.json();
    }).catch(error => {
      feedPromise = undefined;
      throw error;
    });
  }
  const {experiments} = await feedPromise;
  if (!isCurrent()) return;
  const originalExperiment = experiments.find(entry => String(entry.id) === requestedExperiment) ?? experiments[0];
  const experiment = experimentView(originalExperiment,scientificHold);
  const initialGroup = experiment.groups.find(group => group.id === query.get('group')) ?? experiment.groups[0];
  document.title = 'Experiment ' + experiment.id + ' | Virtual Staining Benchmark';
  main.innerHTML = `<section class="experiment-explorer" aria-labelledby="experiment-page-title">
    ${scientificHold?.active?`<div class="callout" role="alert"><strong>Historical MIST/ER values are diagnostic only.</strong> ${escapeHtml(scientificHold.reason)} These evidence tables retain original reported values for audit. MIST/ER endpoints are excluded from benchmark comparisons.</div>`:''}
    <header class="experiment-hero"><div><p>Virtual Staining Benchmark</p><h1 id="experiment-page-title">Experiment results</h1></div>
      <p>Explore the aggregate results, protocol details, and follow-up analyses for the five studies.</p></header>
    <nav class="experiment-nav" aria-label="Choose an experiment">
      ${experiments.map(entry => `<a href="${experimentHref(entry)}"${entry.id === experiment.id ? ' aria-current="page"' : ''}>
        <span>Experiment ${entry.id}</span><strong>${escapeHtml(entry.title)}</strong></a>`).join('')}
    </nav>
    <section class="experiment-panel" aria-labelledby="experiment-study-title">
      <div class="experiment-study"><div><h2 id="experiment-study-title">${escapeHtml(experiment.title)}</h2><p>${escapeHtml(experiment.summary)}</p></div>
        <a href="${feedPath}" download>Download all original experiment data (JSON)</a></div>
      ${experiment.originalSummary?`<details class="experiment-sources"><summary>Original study summary · historical diagnostic context</summary><p>This original summary includes blocked comparisons and is retained for audit, rather than as a current scientific conclusion.</p><p>${escapeHtml(experiment.originalSummary)}</p></details>`:''}
      ${renderSources(experiment)}
      <label class="experiment-group-selector"><span>Evidence set</span><select name="group" aria-label="Evidence set">${experiment.groups.map(group => `<option value="${escapeHtml(group.id)}"${group === initialGroup ? ' selected' : ''}>${escapeHtml(group.title)}</option>`).join('')}</select></label>
      <div data-experiment-group></div>
    </section>
  </section>`;
  const selector = main.querySelector('[name="group"]');
  function showGroup(group) {
    const current = main.querySelector('[data-experiment-group]');
    const replacement = current.cloneNode(false);
    current.replaceWith(replacement);
    bindGroup(replacement, experiment, group);
  }
  selector.addEventListener('change', () => {
    const group = experiment.groups.find(entry => entry.id === selector.value);
    const groupUrl = experimentHref(experiment, group);
    history.replaceState(null, '', groupUrl);
    showGroup(group);
  });
  showGroup(initialGroup);
}
