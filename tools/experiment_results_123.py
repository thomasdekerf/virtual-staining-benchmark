"""Selected, presentation-ready source data for manuscript experiments 1–3."""

from __future__ import annotations

import csv
import json
import re
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
from statistics import mean, median

MANUSCRIPT = Path('manuscript_nbe')
REPRODUCTION = MANUSCRIPT / 'reproduction_assets'
BENCHMARK = MANUSCRIPT / 'benchmark_assets'
CONTROLS = MANUSCRIPT / 'control_assets'
FAILURE = MANUSCRIPT / 'failure_audit_assets' / 'source_data'
AUDIT = Path('artifacts/automated_stain_audit_all_models_20261130/results')
DATASETS = {
    'orion': 'ORION CRC', 'BCI': 'BCI', 'MIST': 'MIST', 'IHC4BC': 'IHC4BC',
    'her2match': 'HER2Match', 'finland': 'Finland', 'skin': 'DermaRepo',
    'dermarepo': 'DermaRepo', 'hemit_dataset': 'HEMIT',
}
MARKERS = {'cd3': 'CD3', 'panck': 'panCK'}


def _csv(workspace, path):
    with (workspace / path).open(newline='', encoding='utf-8') as source:
        return list(csv.DictReader(source))


def _json(workspace, path):
    return json.loads((workspace / path).read_text(encoding='utf-8'))


def _source(label, path):
    return dict(label=label, path=path.as_posix())


def _text(key, label):
    return dict(key=key, label=label, type='text')


def _number(key, label, digits=4, *, unit=None, direction=None, context=False):
    column = dict(key=key, label=label, type='number', digits=digits)
    if unit:
        column['unit'] = unit
    if direction:
        column['direction'] = direction
    if context:
        column['role'] = 'context'
    return column


def _count(key, label):
    return _number(key, label, 0, context=True)


def _group(id, title, description, columns, rows, *, filters, row_labels, defaults=(),
           initial=None, visible=(), zero=(), intervals=None, shared_scales=()):
    group = dict(id=id, title=title, description=description, columns=columns, rows=rows,
                 filters=list(filters), rowLabels=list(row_labels), defaultMetrics=list(defaults),
                 defaultColumns=list(visible or row_labels))
    if initial:
        group['defaultFilters'] = initial
    if zero:
        group['zeroReference'] = list(zero)
    if intervals:
        group['intervals'] = intervals
    if shared_scales:
        group['sharedScales'] = [list(keys) for keys in shared_scales]
    return group


def _num(value):
    return float(value) if value not in ('', None) else None


def _pct(value):
    number = _num(value)
    return number * 100 if number is not None else None


def _integer(value):
    number = _num(value)
    if number is None:
        return None
    if not number.is_integer():
        raise ValueError(f'Expected an integer count, received {value!r}')
    return int(number)


def _shown(value):
    return value.replace('_', ' ').capitalize() if value else None


def _source_rows(raw, columns):
    result = {}
    for column in columns:
        key = column['key']
        value = raw.get(key)
        if column['type'] == 'number':
            value = _integer(value) if column['digits'] == 0 else _num(value)
        result[key] = value if value != '' else None
    return result


def _experiment_one(workspace):
    literature_path = REPRODUCTION / 'literature_score_comparisons.csv'
    ledger_path = REPRODUCTION / 'reproduction_ledger.csv'
    ledger_scores_path = REPRODUCTION / 'reproduction_score_comparisons.csv'
    coverage_path = REPRODUCTION / 'reproduction_coverage.csv'
    literature = _csv(workspace, literature_path)
    pairs = [row for row in literature if row['status'] == 'paired']
    endpoint_specs = [('SSIM', None, 'higher'), ('PSNR', 'dB', 'higher'),
                      ('LPIPS', None, 'lower'), ('Pearson r', None, 'higher')]
    endpoints = {metric for metric, _, _ in endpoint_specs}
    groups = []
    for metric, unit, direction in endpoint_specs:
        rows = []
        for raw in pairs:
            if raw['metric'] != metric:
                continue
            delta = float(raw['benchmark_minus_paper'])
            rows.append(dict(dataset=DATASETS[raw['dataset']], target=raw['target'], method=raw['method'],
                             study=raw['study'], location=raw['paper_location'],
                             paper=float(raw['paper_value']), benchmark=float(raw['benchmark_value']),
                             gap=delta if direction == 'higher' else -delta, absolute_gap=abs(delta),
                             tolerance=_num(raw['absolute_agreement_band']),
                             outcome=_shown(raw['band_outcome']), paper_test_n=_integer(raw['paper_test_n']),
                             benchmark_test_n=_integer(raw['benchmark_test_n']),
                             protocol=raw['protocol_difference']))
        rows.sort(key=lambda row: (row['dataset'], row['target'], row['method'], row['study'], row['location']))
        columns = [
            _text('dataset', 'Dataset'), _text('target', 'Target'), _text('method', 'Method'),
            _text('study', 'Study'), _text('location', 'Paper location'),
            _number('paper', 'Published', unit=unit, direction=direction),
            _number('benchmark', 'Benchmark', unit=unit, direction=direction),
            _number('gap', 'Signed gap', unit=unit),
            _number('absolute_gap', 'Absolute gap', unit=unit, direction='lower'),
            _number('tolerance', 'Agreement band', unit=unit, context=True),
            _text('outcome', 'Fixed-band outcome'), _count('paper_test_n', 'Published test count'),
            _count('benchmark_test_n', 'Benchmark test count'), _text('protocol', 'Protocol differences'),
        ]
        absolute_midpoint = f"{median(row['absolute_gap'] for row in rows):.3g}"
        if unit:
            absolute_midpoint = f'{absolute_midpoint} {unit}'
        groups.append(_group(
            f'literature-{metric.lower().replace(" ", "-")}', f'{metric} literature comparisons',
            f'{len(rows)} matched score pairs had a median absolute gap of {absolute_midpoint}. A positive signed gap '
            'favours the benchmark. Sample counts follow each source’s reporting unit. Fixed agreement bands are '
            'descriptive tolerances.',
            columns, rows, filters=('dataset', 'target', 'method', 'study', 'outcome'),
            row_labels=('dataset', 'target', 'method', 'study'),
            defaults=('gap', 'paper', 'benchmark'), zero=('gap',), shared_scales=(('paper', 'benchmark'),)))

    coverage = {row['claim_id']: row for row in _csv(workspace, coverage_path)}
    ledger_rows = []
    for raw in _csv(workspace, ledger_path):
        design = coverage[raw['claim_id']]
        retained_failure = re.sub(r'\s*\((?:job )?\d{7}(?:_\d+)?\)|(?<=\()job \d{7}(?:_\d+)?, ', '',
                                  raw['adaptation_failure_evidence'])
        ledger_rows.append(dict(
            claim=raw['claim_id'], method=raw['method'], paper_result=raw['published_result'],
            paper_score=f"{raw['published_metric']}: {raw['published_value']} {raw['published_unit']}".rstrip(),
            benchmark_task=design['benchmark_task'], benchmark_status=_shown(design['benchmark_run_status']),
            replay_status=_shown(raw['replay_status']), replay=raw['replay_evidence'],
            retraining_status=_shown(raw['retraining_status']), retraining=raw['retraining_evidence'],
            benchmark_test_fields=_integer(raw['benchmark_test_fields']), benchmark_lpips=_num(raw['benchmark_lpips']),
            test_fields_status=_shown(design['test_fields_status']), geometry_status=_shown(design['geometry_status']),
            scorer_status=_shown(design['primary_scorer_status']), recipe_status=_shown(design['recipe_status']),
            protocol=design['evidence_summary'], retained_failure=retained_failure or None,
        ))
    groups.append(_group(
        'claim-ledger', 'Claim reproduction ledger',
        'The 19 named claims were audited separately from the literature score pairs. No exact replay reached '
        'scoring and no faithful retraining completed. Recorded outcomes include adaptations, failures and '
        'an author-checkpoint transfer. Use the protocol columns to interpret differences between scores.',
        [_text('claim', 'Claim'), _text('method', 'Method'), _text('paper_result', 'Published result'),
         _text('paper_score', 'Published endpoint and score'), _text('benchmark_task', 'Benchmark task'),
         _text('benchmark_status', 'Benchmark evidence'), _text('replay_status', 'Replay status'),
         _text('retraining_status', 'Retraining status'), _count('benchmark_test_fields', 'Benchmark test fields'),
         _number('benchmark_lpips', 'Benchmark LPIPS', direction='lower'),
         _text('test_fields_status', 'Test fields'), _text('geometry_status', 'Geometry'),
         _text('scorer_status', 'Primary scorer'), _text('recipe_status', 'Recipe'),
         _text('protocol', 'Protocol evidence'), _text('replay', 'Replay evidence'),
         _text('retraining', 'Retraining evidence'), _text('retained_failure', 'Retained failure or transfer')],
        ledger_rows, filters=('method', 'benchmark_status', 'replay_status', 'retraining_status'),
        row_labels=('claim', 'method'), defaults=('benchmark_lpips',),
        visible=('claim', 'method', 'paper_result', 'benchmark_task', 'benchmark_status',
                 'replay_status', 'retraining_status')))

    ledger_columns = [
        _text('claim_id', 'Claim'), _text('method', 'Method'), _text('endpoint_role', 'Endpoint role'),
        _text('paper_task', 'Paper task'), _text('published_metric', 'Published endpoint'),
        _text('published_value', 'Published value'), _text('benchmark_task', 'Benchmark task'),
        _text('benchmark_metric', 'Benchmark endpoint'), _text('benchmark_value', 'Benchmark value'),
        _text('benchmark_status', 'Benchmark evidence'), _text('unit', 'Unit'),
        _count('benchmark_n', 'Benchmark test fields'),
        _text('benchmark_defined_n', 'Defined benchmark fields'), _text('marker', 'Marker'),
        _text('protocol_difference', 'Protocol differences'),
    ]
    groups.append(_group(
        'claim-endpoints', 'Ledger endpoint details',
        'Additional endpoints include task, marker and scorer variants. Scores retain their source units; '
        'some published values are qualitative.', ledger_columns,
        [_source_rows(dict(raw, benchmark_status=_shown(coverage[raw['claim_id']]['benchmark_run_status'])),
                      ledger_columns) for raw in _csv(workspace, ledger_scores_path)],
        filters=('claim_id', 'endpoint_role', 'published_metric', 'benchmark_metric', 'benchmark_status'),
        row_labels=('claim_id', 'method', 'published_metric', 'paper_task', 'marker'),
        visible=('claim_id', 'method', 'published_metric', 'published_value', 'benchmark_metric',
                 'benchmark_value', 'benchmark_status')))

    audit_columns = [
        _text('dataset', 'Dataset'), _text('target', 'Target'), _text('method', 'Method'), _text('metric', 'Endpoint'),
        _text('study', 'Study'), _text('paper_location', 'Paper location'), _text('status', 'Pairing decision'),
        _text('paper_value', 'Published value'), _text('benchmark_value', 'Benchmark value'),
        _count('paper_test_n', 'Published test count'), _count('benchmark_test_n', 'Benchmark test count'),
        _text('protocol_difference', 'Protocol evidence'),
    ]
    audit_rows = []
    for raw in literature:
        if raw['status'] == 'paired' and raw['metric'] in endpoints:
            continue
        row = _source_rows(raw, audit_columns)
        row.update(dataset=DATASETS[raw['dataset']], status=_shown(raw['status']))
        audit_rows.append(row)
    groups.append(_group(
        'additional-literature', 'Other literature evidence',
        'FID and KID pairs, unpaired endpoints and duplicate entries from the literature audit. These records '
        'are outside the 293-pair signed-gap analysis. Source values use endpoint-specific scales.',
        audit_columns, audit_rows, filters=('dataset', 'study', 'metric', 'status'),
        row_labels=('dataset', 'target', 'method', 'study', 'metric', 'paper_location'),
        visible=('dataset', 'method', 'study', 'metric', 'status', 'paper_value', 'benchmark_value')))

    return dict(
        id=1, title='Published-result reproduction',
        summary='The benchmark compares 293 score pairs from 22 publications across eight datasets. The independent '
                '19-claim ledger records what happened when published results were reviewed for replay, retraining and adaptation.',
        groups=groups,
        notes=['Score pairs match the named dataset, task, method family and metric. Field selection, image geometry, '
               'training and scoring can differ. A single benchmark checkpoint can appear in more than one pair.'],
        sources=[_source('Literature audit', literature_path), _source('Named claim ledger', ledger_path),
                 _source('Ledger endpoint details', ledger_scores_path), _source('Claim protocol coverage', coverage_path)],
    )


def _main_profiles(workspace):
    evaluations = [raw for raw in _csv(workspace, BENCHMARK / 'evaluations.csv') if raw['selected_main_cohort'] == 'True']
    ids = {raw['evaluation_id'] for raw in evaluations}
    measures = defaultdict(dict)
    for raw in _csv(workspace, BENCHMARK / 'measurements.csv'):
        if raw['evaluation_id'] in ids:
            measures[raw['evaluation_id']][raw['metric']] = raw
    profiles = {}
    for raw in evaluations:
        label = raw['display_name']
        if sum(item['dataset'] == raw['dataset'] and item['display_name'] == label for item in evaluations) > 1:
            label = f"{label} · {raw['model_variant']}"
        profiles[(DATASETS[raw['dataset']], raw['run_id'])] = (raw, measures[raw['evaluation_id']], label)
    return profiles


def _reference_shift_group(workspace, model_names):
    path = CONTROLS / 'unstained_reference_controls.csv'
    metrics = [
        _number('lpips', 'LPIPS', direction='lower'), _number('rgb_ssim', 'SSIM', direction='higher'),
        _number('rgb_psnr', 'PSNR', 3, unit='dB', direction='higher'),
        _number('rgb_mae', 'RGB error', direction='lower'),
        _number('hematoxylin_pixel_mae', 'Pixelwise haematoxylin error', unit='OD', direction='lower'),
        _number('hematoxylin_mean_mae', 'Field-mean haematoxylin error', unit='OD', direction='lower'),
        _number('eosin_pixel_mae', 'Pixelwise eosin error', unit='OD', direction='lower'),
        _number('eosin_mean_mae', 'Field-mean eosin error', unit='OD', direction='lower'),
    ]
    directions = {'x+': 'Positive x', 'x-': 'Negative x', 'y+': 'Positive y', 'y-': 'Negative y'}
    by_condition = defaultdict(dict)
    by_width = defaultdict(lambda: defaultdict(list))
    for raw in _csv(workspace, path):
        dataset = DATASETS[raw['dataset']]
        model = model_names.get(raw['model'], 'Measured-reference control')
        offset = _integer(raw['offset_px'])
        direction = 'Histogram permutation'
        if offset == 0:
            direction = 'Original alignment'
        elif offset is not None:
            displacement = re.search(r'[xy][+-][248]', raw['condition'])
            direction = directions[displacement.group()[:2]]
            by_width[(dataset, model, offset)][raw['metric']].append(float(raw['group_macro_mean']))
        by_condition[(dataset, model, offset, direction)][raw['metric']] = float(raw['group_macro_mean'])
    for key, values in by_width.items():
        by_condition[(*key, 'Four-direction mean')] = {metric: mean(values) for metric, values in values.items()}
    rows = [dict(dataset=dataset, model=model, offset=offset, direction=direction, **values)
            for (dataset, model, offset, direction), values in sorted(
                by_condition.items(), key=lambda item: (*item[0][:2], item[0][2] or 0, item[0][3]))]
    return _group(
        'unstained-shifts', 'Reference shifts in Finland and DermaRepo',
        'Predictions and 240-pixel scoring supports stayed fixed for 18 methods. Means weight the 12 Finland '
        'slides or three DermaRepo accessions equally. Eight native pixels correspond to about 2.82 μm in '
        'Finland and a nominal 4 μm in DermaRepo. BBDM was outside this cached-prediction panel.',
        [_text('dataset', 'Dataset'), _text('model', 'Model'), _count('offset', 'Offset (px)'),
         _text('direction', 'Reference transformation'), *metrics], rows,
        filters=('dataset', 'model', 'offset', 'direction'), row_labels=('dataset', 'model', 'offset', 'direction'),
        defaults=('lpips',), initial={'dataset': 'Finland'})


def _detector_group(workspace):
    path = CONTROLS / 'orion_detector_controls.csv'
    conditions = {'identity': 'Identity', 'appearance_light': 'Lightened reference',
                  'appearance_dark': 'Darkened reference', 'relocate_1': 'One window exchange',
                  'relocate_4': 'Four window exchanges', 'nafnet': 'NAFNet output',
                  'implicitstainer': 'ImplicitStainer output'}
    by_slide = defaultdict(dict)
    for raw in _csv(workspace, path):
        key = (raw['condition'], int(raw['slide_index']))
        by_slide[key]['fields'] = int(raw['fields'])
        scorer = raw['evaluator']
        metric = raw['metric'] if scorer == 'image' else f"{scorer}_{raw['metric']}"
        by_slide[key][metric] = float(raw['value'])
    rows = []
    for condition, label in conditions.items():
        slides = [values for (key, _), values in by_slide.items() if key == condition]
        macro = {metric: mean(values[metric] for values in slides) for metric in slides[0] if metric != 'fields'}
        rows.append(dict(condition=label, weighting='Equal-slide mean', fields=sum(values['fields'] for values in slides), **macro))
        for (key, slide), metrics in sorted(by_slide.items()):
            if key == condition:
                rows.append(dict(condition=label, weighting=f'Slide {slide}', **metrics))
    columns = [_text('condition', 'Condition'), _text('weighting', 'Weighting or slide'), _count('fields', 'Fields'),
               _number('lpips', 'LPIPS', direction='lower'), _number('ssim', 'SSIM', direction='higher'),
               _number('psnr', 'PSNR', 3, unit='dB', direction='higher'),
               _number('hematoxylin_hist_w1', 'Haematoxylin histogram distance', direction='lower'),
               _number('eosin_hist_w1', 'Eosin histogram distance', direction='lower')]
    for key, detector in [('hovernet', 'HoVer-Net'), ('cellpose_sam', 'Cellpose-SAM')]:
        columns.extend([
            _number(f'{key}_nuclei_micro_f1', f'{detector} micro-F1', direction='higher'),
            _number(f'{key}_nuclei_f1', f'{detector} field-mean F1', direction='higher'),
            _number(f'{key}_nuclei_mask_dice', f'{detector} mask Dice', direction='higher'),
            _number(f'{key}_nuclei_count_abs_error', f'{detector} count error', direction='lower'),
        ])
    return _group(
        'orion-detectors', 'ORION image and detector controls',
        'Two slides contributed 12 fields each. The same detector on unmodified chemical H&E supplies its '
        'reference output. Window exchanges preserve the global RGB histogram while relocating tissue content.',
        columns, rows, filters=('condition', 'weighting'), row_labels=('condition', 'weighting'),
        defaults=('hovernet_nuclei_micro_f1', 'cellpose_sam_nuclei_micro_f1'),
        initial={'weighting': 'Equal-slide mean'}, visible=('condition', 'weighting', 'fields'))


def _experiment_two(workspace, model_names):
    profiles = _main_profiles(workspace)
    order_rows = []
    for raw in _csv(workspace, CONTROLS / 'pairwise_order.csv'):
        dataset = raw['dataset']
        cohort = [profile for (name, _), profile in profiles.items() if name == dataset]
        prefix = 'mif_' if dataset == 'HEMIT' else ''
        best_lpips = min(cohort, key=lambda profile: float(profile[1][prefix + 'lpips']['value']))[2]
        best_ssim = max(cohort, key=lambda profile: float(profile[1][prefix + 'ssim']['value']))[2]
        order_rows.append(dict(dataset=dataset, runs=int(raw['runs']), pairs=int(raw['pairs']),
                               ties=int(raw['tied_pairs']), reversals=int(raw['opposite_preference']),
                               reversal_percent=_pct(raw['fraction_of_untied']),
                               best_lpips=best_lpips, best_ssim=best_ssim))
    order = _group(
        'rank-disagreement', 'LPIPS and SSIM rank disagreement',
        'One row per fixed cohort. The percentage uses untied run pairs. MIST and IHC4BC use HER2; HEMIT uses '
        'feature distance and structural similarity on normalized numerical fluorescence channels.',
        [_text('dataset', 'Dataset'), _text('best_lpips', 'Lowest LPIPS'), _text('best_ssim', 'Highest SSIM'),
         _count('runs', 'Scored runs'), _count('pairs', 'Run pairs'),
         _count('ties', 'Tied pairs'), _count('reversals', 'Opposite preferences'),
         _number('reversal_percent', 'Opposite preferences', 1, unit='%')], order_rows,
        filters=('dataset',), row_labels=('dataset',), defaults=('reversal_percent',),
        visible=('dataset', 'best_lpips', 'best_ssim', 'runs', 'pairs', 'reversals'))

    scores = []
    weighting = []
    hemit = []
    for (dataset, _), (raw, metrics, model) in profiles.items():
        value = lambda key: _num(metrics.get(key, {}).get('value'))
        prefix = 'mif_' if dataset == 'HEMIT' else ''
        scores.append(dict(dataset=dataset, model=model, fields=int(raw['fields']), protocol=raw['protocol'],
                           lpips=value(f'{prefix}lpips'), ssim=value(f'{prefix}ssim'), psnr=value(f'{prefix}psnr'),
                           dab_correlation=value('dab_correlation'), dab_mae=value('dab_od_mae'),
                           dab_fields=_integer(raw['dab_fields'])))
        if dataset == 'HEMIT':
            for channel in ('DAPI', 'CD3', 'panCK'):
                stem = f'mif_{channel}'
                hemit.append(dict(model=model, marker=channel, fields=int(raw['fields']),
                                  defined=_integer(metrics[f'{stem}_pcc']['recorded_metric_fields']),
                                  pcc=value(f'{stem}_pcc'), mae=value(f'{stem}_mae'),
                                  psnr=value(f'{stem}_psnr'), ssim=value(f'{stem}_ssim')))
        if dataset in {'Finland', 'DermaRepo'}:
            lpips = metrics['lpips']
            weighting.append(dict(dataset=dataset, model=model, fields=int(raw['fields']),
                                  groups=12 if dataset == 'Finland' else 3,
                                  tile_mean=value('lpips'), group_mean=_num(lpips['group_macro']),
                                  ci_lower=_num(lpips['group_ci95_lower']), ci_upper=_num(lpips['group_ci95_upper'])))
    score_group = _group(
        'matched-scores', 'Matched runs and stain-specific scores',
        'The eight frozen comparisons contain 177 scored records. DAB correlation uses predicted and measured '
        'field-mean optical density. Its sample count can differ from the image metric count.',
        [_text('dataset', 'Dataset'), _text('model', 'Model or recipe'), _count('fields', 'Test fields'),
         _text('protocol', 'Scoring protocol'), _number('lpips', 'LPIPS', direction='lower'),
         _number('ssim', 'SSIM', direction='higher'), _number('psnr', 'PSNR', 3, unit='dB', direction='higher'),
         _number('dab_correlation', 'Field-mean DAB correlation', direction='higher'),
         _number('dab_mae', 'Field-mean DAB error', unit='OD', direction='lower'), _count('dab_fields', 'DAB fields')],
        sorted(scores, key=lambda row: (row['dataset'], row['lpips'])), filters=('dataset', 'model'),
        row_labels=('dataset', 'model'), defaults=('lpips', 'ssim'), initial={'dataset': 'BCI'},
        visible=('dataset', 'model', 'fields'))

    pair_rows = []
    for raw in _csv(workspace, CONTROLS / 'pairwise_order_details.csv'):
        dataset = raw['dataset']
        pair_rows.append(dict(dataset=dataset, first=profiles[(dataset, raw['first_run'])][2],
                              second=profiles[(dataset, raw['second_run'])][2],
                              lpips=float(raw['lpips_difference']), ssim=float(raw['ssim_difference']),
                              order='Tie' if raw['tied_metric'] == '1' else
                                    'Opposite' if raw['opposite_preference'] == '1' else 'Same'))
    pair_group = _group(
        'individual-pairs', 'Individual run pairs',
        'Each difference is first run minus second run. LPIPS favours smaller scores and SSIM favours larger scores. '
        'Several pairs use the same runs, so pairs are dependent.',
        [_text('dataset', 'Dataset'), _text('first', 'First run'), _text('second', 'Second run'),
         _text('order', 'Preferences'), _number('lpips', 'LPIPS difference'), _number('ssim', 'SSIM difference')],
        pair_rows, filters=('dataset', 'order', 'first', 'second'), row_labels=('dataset', 'first', 'second'),
        defaults=('lpips', 'ssim'), initial={'dataset': 'ORION CRC'},
        visible=('dataset', 'first', 'second', 'order'), zero=('lpips', 'ssim'))
    hemit_group = _group(
        'hemit-channels', 'HEMIT fluorescence channels',
        'HEMIT’s six frozen benchmark recipes used 945 held-out fields. Pearson correlation is calculated '
        'within each crop where both channels vary, then averaged over the defined fields.',
        [_text('model', 'Model'), _text('marker', 'Marker'), _count('fields', 'Test fields'),
         _count('defined', 'Fields with defined PCC'), _number('pcc', 'Spatial Pearson r', direction='higher'),
         _number('mae', 'Intensity error', direction='lower'), _number('psnr', 'PSNR', 3, unit='dB', direction='higher'),
         _number('ssim', 'SSIM', direction='higher')], hemit, filters=('model', 'marker'),
        row_labels=('model', 'marker'), defaults=('pcc',), visible=('model', 'marker', 'defined'))
    weighting_group = _group(
        'specimen-weighting', 'Weighting by field or source group',
        'Both estimates use the same held-out fields. Equal-group LPIPS first averages within a Finland slide or '
        'DermaRepo accession. The interval is a descriptive 95% source-group bootstrap interval.',
        [_text('dataset', 'Dataset'), _text('model', 'Model'), _count('fields', 'Test fields'),
         _count('groups', 'Source groups'), _number('tile_mean', 'Equal-field LPIPS', 6, direction='lower'),
         _number('group_mean', 'Equal-group LPIPS', 6, direction='lower'), _number('ci_lower', 'Group interval lower', 6),
         _number('ci_upper', 'Group interval upper', 6)],
        sorted(weighting, key=lambda row: (row['dataset'], row['group_mean'])), filters=('dataset', 'model'),
        row_labels=('dataset', 'model'), defaults=('tile_mean', 'group_mean'), initial={'dataset': 'Finland'},
        visible=('dataset', 'model', 'fields', 'groups'), intervals={'group_mean': ['ci_lower', 'ci_upper']},
        shared_scales=(('tile_mean', 'group_mean'),))
    return dict(
        id=2, title='Metric choice and reference sensitivity',
        summary='The lowest LPIPS and highest SSIM belonged to different runs in seven of the eight frozen comparisons. '
                'Explore the run pairs, fluorescence channels, source-group weighting and fixed-prediction controls.',
        groups=[order, score_group, pair_group, hemit_group, weighting_group,
                _reference_shift_group(workspace, model_names), _detector_group(workspace)],
        notes=['These panels use the paper’s frozen rosters. More recent benchmark runs appear in the main explorer.',
               'Synthetic reference shifts test sensitivity to known displacements; the residual registration errors are unknown.'],
        sources=[_source('Pairwise preferences', CONTROLS / 'pairwise_order.csv'),
                 _source('Individual pair differences', CONTROLS / 'pairwise_order_details.csv'),
                 _source('Frozen benchmark measurements', BENCHMARK / 'measurements.csv'),
                 _source('Unstained reference controls', CONTROLS / 'unstained_reference_controls.csv'),
                 _source('ORION detector controls', CONTROLS / 'orion_detector_controls.csv')],
    )


def _audit_control_groups(workspace):
    pixels = []
    pixel_specs = [
        ('HER2Match DAB', 'her2match', {'dab_missed_fraction': 'Omission', 'dab_excess_fraction': 'Excess'}),
        ('HEMIT whole-crop CD3', 'hemit_whole_field',
         {'missed_positive_pixel_fraction': 'Omission', 'extra_positive_pixel_fraction': 'Excess'}),
    ]
    for assay, source, endpoints in pixel_specs:
        report = _json(workspace, AUDIT / source / 'report.json')
        for key, endpoint in endpoints.items():
            control = report['controls'][key]
            for phase in ('calibration', 'confirmation'):
                case = control[phase]
                false = case['false_flags']
                edit = case['detected_edits']
                pixels.append(dict(assay=assay, endpoint=endpoint, phase=phase.capitalize(),
                                   groups=case['matched_control_groups'], fields=case['matched_control_fields'],
                                   threshold=_pct(control['threshold']), false_flags=false['flagged'],
                                   detections=edit['flagged'], false_rate=_pct(false['group_macro_rate']),
                                   detection_rate=_pct(edit['group_macro_rate'])))
    pixel_group = _group(
        'pixel-controls', 'Pixel-assay calibration and confirmation',
        'Controls pair synthetic stain additions or deletions with nuisance conditions on measured images. '
        'Calibration and confirmation use separate cases or fields of view. Rates weight eligible groups equally.',
        [_text('assay', 'Assay'), _text('endpoint', 'Discrepancy'), _text('phase', 'Control split'),
         _count('groups', 'Matched groups'), _count('fields', 'Matched crops'),
         _number('threshold', 'Flag threshold', 1, unit='%', context=True),
         _count('false_flags', 'Nuisance flags'), _count('detections', 'Detected edits'),
         _number('false_rate', 'Nuisance flag rate', 1, unit='%', direction='lower'),
         _number('detection_rate', 'Edit detection rate', 1, unit='%', direction='higher')],
        pixels, filters=('assay', 'endpoint', 'phase'), row_labels=('assay', 'endpoint', 'phase'),
        defaults=('false_rate', 'detection_rate'), initial={'phase': 'Confirmation'},
        visible=('assay', 'endpoint', 'phase', 'fields', 'detections', 'false_flags'))
    control_names = {
        'identity_positive_agreement': 'Agreement on measured positives',
        'identity_negative_agreement': 'Agreement on measured negatives',
        'gain_low_positive_flips': 'Lower gain: positive class flips',
        'gain_low_negative_flips': 'Lower gain: negative class flips',
        'gain_high_positive_flips': 'Higher gain: positive class flips',
        'gain_high_negative_flips': 'Higher gain: negative class flips',
        'shift_one_positive_flips': 'One-pixel shift: positive class flips',
        'shift_one_negative_flips': 'One-pixel shift: negative class flips',
        'delete_detected': 'Detected deletions', 'add_detected': 'Detected insertions',
    }
    controls = _json(workspace, AUDIT / 'hemit_release' / 'report.json')['controls']
    cells = []
    for marker, report in controls.items():
        for endpoint, label in control_names.items():
            entry = report['confirmation'][endpoint]
            cells.append(dict(marker=MARKERS[marker], endpoint=label, rate=_pct(entry['group_macro_rate']),
                              events=entry['events'], cells=entry['eligible_cells'], groups=entry['eligible_fovs'],
                              cutoff=report['calibration_gate']['threshold']))
    cell_group = _group(
        'cell-controls', 'HEMIT held-out cell controls',
        'Intensity cutoffs were fitted to released labels using six measured validation fields of view. '
        'The independent confirmation rates average four measured fields of view equally.',
        [_text('marker', 'Marker'), _text('endpoint', 'Control endpoint'),
         _count('groups', 'Eligible fields of view'), _count('cells', 'Eligible cells'), _count('events', 'Events'),
         _number('cutoff', 'Calibrated intensity cutoff', 5, context=True),
         _number('rate', 'Equal-field-of-view rate', 2, unit='%')], cells,
        filters=('marker', 'endpoint'), row_labels=('marker', 'endpoint'), defaults=('rate',),
        visible=('marker', 'endpoint', 'groups', 'cells', 'events'))
    return pixel_group, cell_group


def _neutral_labels(source_ids, label):
    # Keep public labels stable within the frozen panel without exposing source order or coordinates.
    order = sorted(set(source_ids), key=lambda key: sha256(f'experiment-3:{label}:{key}'.encode()).digest())
    return {key: f'{label} {index:02}' for index, key in enumerate(order, 1)}


def _experiment_three(workspace, public_models):
    her2_path = FAILURE / 'her2match_model_scores.csv'
    cases_path = FAILURE / 'her2match_case_area_bias.csv'
    hemit_path = FAILURE / 'hemit_model_scores.csv'
    fovs_path = FAILURE / 'hemit_fov_marker_scores.csv'
    her2_source = _csv(workspace, her2_path)
    hemit_source = _csv(workspace, hemit_path)
    her2_models = {row['model']: row['name'] for row in her2_source if row['model'] in public_models}
    hemit_models = {row['model']: row['name'] for row in hemit_source if row['model'] in public_models}
    her2 = []
    for raw in her2_source:
        if raw['model'] not in her2_models:
            continue
        her2.append(dict(model=raw['name'], crops=int(raw['test_crops']), invalid=int(raw['invalid_predictions']),
                         bias=float(raw['case_mean_dab_area_bias_pp']),
                         omitted=_pct(raw['missed_case_mean_pixel_fraction']),
                         excess=_pct(raw['extra_case_mean_pixel_fraction']),
                         omission_crops=int(raw['missed_assessed_crops']), excess_crops=int(raw['extra_assessed_crops']),
                         omission_cases=int(raw['missed_assessed_cases']), excess_cases=int(raw['extra_assessed_cases']),
                         omission_flags=int(raw['missed_flagged_crops']), excess_flags=int(raw['extra_flagged_crops']),
                         omission_rate=_pct(raw['missed_case_mean_flag_rate']),
                         excess_rate=_pct(raw['extra_case_mean_flag_rate'])))
    discrepancy_columns = [_number('bias', 'DAB-positive area bias', 2, unit='pp'),
                           _number('omitted', 'Measured-positive pixels omitted', 2, unit='%', direction='lower'),
                           _number('excess', 'Eligible negative pixels with excess', 2, unit='%', direction='lower')]
    coverage_columns = [_count('omission_crops', 'Crops eligible for omission'),
                        _count('excess_crops', 'Crops eligible for excess'),
                        _count('omission_flags', 'Crops flagged for omission'),
                        _count('excess_flags', 'Crops flagged for excess')]
    her2_group = _group(
        'her2match-models', 'HER2Match DAB amount and location',
        'Of the 60 shared test crops from five author cases, seven crops from two cases met omission criteria; '
        '40 from five cases met excess criteria. A two-pixel tolerance applies. Positive area bias means more '
        'virtual DAB area. Scores weight cases equally. Flags indicate discrepancies strictly greater than 5%.',
        [_text('model', 'Model'), _count('crops', 'Test crops'), _count('invalid', 'Invalid outputs'),
         *discrepancy_columns, *coverage_columns, _count('omission_cases', 'Eligible omission cases'),
         _count('excess_cases', 'Eligible excess cases'),
         _number('omission_rate', 'Equal-case omission flag rate', 2, unit='%', direction='lower'),
         _number('excess_rate', 'Equal-case excess flag rate', 2, unit='%', direction='lower')],
        sorted(her2, key=lambda row: row['omitted']), filters=('model',), row_labels=('model',),
        defaults=('omitted', 'excess'), visible=('model', 'omission_crops', 'excess_crops'), zero=('bias',))

    case_source = _csv(workspace, cases_path)
    case_labels = _neutral_labels((raw['case'] for raw in case_source), 'Author case')
    case_rows = [dict(model=her2_models[raw['model']], case=case_labels[raw['case']],
                      bias=_num(raw['area_bias_pp']), omitted=_pct(raw['missed_pixel_fraction']),
                      excess=_pct(raw['extra_pixel_fraction']), omission_crops=int(raw['missed_assessed_crops']),
                      excess_crops=int(raw['extra_assessed_crops']), omission_flags=_integer(raw['missed_flagged_crops']),
                      excess_flags=_integer(raw['extra_flagged_crops']))
                 for raw in case_source if raw['model'] in her2_models]
    case_group = _group(
        'her2match-cases', 'HER2Match results by author case',
        'The same neutral case labels are used across models. A dash marks an undefined score; check the eligible crop count.',
        [_text('model', 'Model'), _text('case', 'Author case'), *discrepancy_columns, *coverage_columns], case_rows,
        filters=('model', 'case'), row_labels=('model', 'case'), defaults=('omitted', 'excess'),
        initial={'model': 'STABLE'}, visible=('model', 'case', 'omission_crops', 'excess_crops'), zero=('bias',))

    marker_rows, field_rows = [], []
    for raw in hemit_source:
        if raw['model'] not in hemit_models:
            continue
        for key, marker in MARKERS.items():
            marker_rows.append(dict(model=raw['name'], marker=marker,
                                    positive=int(raw[f'{key}_positive_cells']), negative=int(raw[f'{key}_negative_cells']),
                                    missed=int(raw[f'{key}_missing_cells']), extra=int(raw[f'{key}_excess_cells']),
                                    omission=_pct(raw[f'{key}_fov_mean_missing_fraction']),
                                    excess=_pct(raw[f'{key}_fov_mean_excess_fraction']),
                                    average_precision=_num(raw[f'{key}_fov_mean_average_precision'])))
        prefix = 'cd3_whole_field_fov_mean_'
        field_rows.append(dict(model=raw['name'], crops=int(raw['whole_field_test_crops']),
                               invalid=int(raw['whole_field_invalid_predictions']),
                               reference_area=_num(raw[f'{prefix}reference_positive_area_pct']),
                               predicted_area=_num(raw[f'{prefix}prediction_positive_area_pct']),
                               area_error=_num(raw[f'{prefix}positive_area_absolute_error_pp']),
                               average_precision=_num(raw[f'{prefix}coarse_cd3_average_precision']),
                               omission=_pct(raw[f'{prefix}missed_positive_pixel_fraction']),
                               excess=_pct(raw[f'{prefix}extra_positive_pixel_fraction'])))
    cell_columns = [_count('positive', 'Released positive cells'), _count('negative', 'Released negative cells'),
                    _count('missed', 'Missed cells'), _count('extra', 'Extra calls'),
                    _number('omission', 'Positives missed', 2, unit='%', direction='lower'),
                    _number('excess', 'Negatives called positive', 2, unit='%', direction='lower'),
                    _number('average_precision', 'Average precision', direction='higher')]
    cells_group = _group(
        'hemit-cells', 'HEMIT matched-cell CD3 and panCK',
        '2,668 cells per marker were evaluated across 113 crops from 15 source fields of view. Rates and average '
        'precision weight fields of view equally. Counts pool all cells. Each measured cell region is shared across models.',
        [_text('model', 'Model'), _text('marker', 'Marker'), *cell_columns], marker_rows,
        filters=('model', 'marker'), row_labels=('model', 'marker'), defaults=('omission', 'excess'),
        initial={'marker': 'CD3'}, visible=('model', 'marker', 'positive', 'negative'))
    field_group = _group(
        'hemit-fields', 'HEMIT whole-crop CD3',
        '120 test crops contributed to the whole-crop assay. Omission was assessable in 102 crops and excess '
        'in all 120. Pixels use an intensity cutoff of 32/255 and a one-pixel tolerance. Coarse average precision '
        'ranks 16 × 16-pixel windows. Scores weight source fields of view equally.',
        [_text('model', 'Model'), _count('crops', 'Test crops'), _count('invalid', 'Invalid outputs'),
         _number('reference_area', 'Measured positive area', 2, unit='%'),
         _number('predicted_area', 'Predicted positive area', 2, unit='%'),
         _number('area_error', 'Absolute positive area error', 2, unit='pp', direction='lower'),
         _number('average_precision', 'Coarse spatial average precision', direction='higher'),
         _number('omission', 'Measured-positive pixels omitted', 2, unit='%', direction='lower'),
         _number('excess', 'Eligible negative pixels with excess', 2, unit='%', direction='lower')], field_rows,
        filters=('model',), row_labels=('model',), defaults=('reference_area', 'predicted_area'),
        visible=('model', 'crops', 'invalid'))

    fov_source = _csv(workspace, fovs_path)
    fov_labels = _neutral_labels((raw['group'] for raw in fov_source), 'Field of view')
    fov_rows = [dict(model=hemit_models[raw['model']], marker=MARKERS[raw['marker']], group=fov_labels[raw['group']],
                     positive=int(raw['positive_cells']), negative=int(raw['negative_cells']),
                     missed=int(raw['missing_cells']), extra=int(raw['excess_cells']),
                     omission=_pct(raw['missing_fraction']), excess=_pct(raw['excess_fraction']),
                     average_precision=_num(raw['average_precision']), precision=_num(raw['precision']),
                     called=_pct(raw['called_positive_fraction']), measured=_pct(raw['measured_positive_fraction']),
                     bias=_num(raw['positive_fraction_bias_pp']))
                for raw in fov_source if raw['model'] in hemit_models]
    fov_group = _group(
        'hemit-fovs', 'HEMIT results by field of view',
        'Neutral field-of-view labels are consistent across models and markers. Counts give denominators for '
        'each shared measured region. A dash marks an undefined metric.',
        [_text('model', 'Model'), _text('marker', 'Marker'), _text('group', 'Source field of view'), *cell_columns,
         _number('precision', 'Precision at the fixed cutoff', direction='higher'),
         _number('called', 'Predicted positive cell fraction', 2, unit='%'),
         _number('measured', 'Measured positive cell fraction', 2, unit='%'),
         _number('bias', 'Positive cell fraction bias', 2, unit='pp')], fov_rows,
        filters=('model', 'marker', 'group'), row_labels=('model', 'marker', 'group'),
        defaults=('omission', 'excess'), initial={'model': 'U-Net', 'marker': 'CD3'},
        visible=('model', 'marker', 'group', 'positive', 'negative'), zero=('bias',))
    pixel_controls, cell_controls = _audit_control_groups(workspace)
    notes = ['Omission and excess use different denominators. A model can reproduce total stain area while moving '
             'the stain to other pixels or cells.',
             'These automated assays measure image-level stain correspondence and agreement with released research '
             'labels. Independent clinical HER2 grading and unseen-cohort validation remain pending.']
    if len(her2_models) != len(her2_source) or len(hemit_models) != len(hemit_source):
        notes.append(f'The website publication registry covers {len(her2_models)} of the {len(her2_source)} '
                     f'HER2Match checkpoints and {len(hemit_models)} of the {len(hemit_source)} HEMIT checkpoints '
                     'in the manuscript audit.')
    return dict(
        id=3, title='Stain omission and excess',
        summary='Compare stain area and spatial agreement across frozen HER2Match and HEMIT predictions. '
                'The audit separates stain missed in measured-positive regions from stain added in eligible negative regions.',
        groups=[her2_group, case_group, cells_group, field_group, fov_group, pixel_controls, cell_controls],
        notes=notes,
        sources=[_source('HER2Match model scores', her2_path), _source('HER2Match case scores', cases_path),
                 _source('HEMIT model scores', hemit_path), _source('HEMIT field-of-view marker scores', fovs_path),
                 _source('HER2Match and HEMIT measured-image controls', AUDIT)],
    )


def build(workspace: Path) -> list[dict]:
    policy = _json(workspace, Path('benchmark-site/tools/published-models.json'))
    model_names = {row['family_id']: row['name'] for row in _csv(workspace, BENCHMARK / 'methods.csv')}
    return [_experiment_one(workspace), _experiment_two(workspace, model_names),
            _experiment_three(workspace, policy['models'])]
