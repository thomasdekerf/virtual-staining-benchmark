"""Export aggregate evidence for the breast pooling and patch-size experiments."""

import csv
import json
from pathlib import Path
from statistics import mean


MODELS = {
    'unet': 'U-Net', 'pix2pix': 'Pix2Pix', 'pyramid': 'Pyramid Pix2Pix', 'asp': 'ASP',
    'pspstain': 'PSPStain', 'cut': 'CUT', 'cyclegan': 'CycleGAN', 'nafnet': 'NAFNet',
    'restormer': 'Restormer', 'cssp2p': 'CSSP2P-GAN',
}
NBE_EVIDENCE = Path('artifacts/nature_bme_20261124')
POOLING_MATCHES = Path('artifacts/breast_ihc/campaign/pooled_comparisons.json')
POOLING_RESULTS = NBE_EVIDENCE / 'results_20261125'
CROP_RESULTS = NBE_EVIDENCE / 'training_crop_20261125/results_20261130'
CROP_NATIVE = CROP_RESULTS / 'nbe_finland_crop_20261125_v1/report.json'
CROP_MOSAIC = CROP_RESULTS / 'nbe_finland_crop_mosaic_20261125_v1/report.json'
CROP_PILOT = NBE_EVIDENCE / 'inference_crop_20261125/report.json'
INTERACTIONS = Path('manuscript_nbe/patch_size_assets/finland_interactions.csv')
SPLITS = {'test': 'Test', 'val': 'Validation'}
CROP_STUDIES = ('Native tiles', 'Matched neighborhoods')
POOLING_ARMS = {'target_only': 'IHC4BC only', 'equal_pool': 'Equal-domain pool',
                'tile_pool': 'Tile-proportional pool'}
POOLING_CONTRASTS = {
    'equal_vs_target_same_updates': 'Equal-domain 6,000 vs IHC4BC only 6,000',
    'equal_extended_vs_target_same_exposure': 'Equal-domain 18,000 vs IHC4BC only 6,000',
    'tile_vs_equal_same_updates': 'Tile-proportional 6,000 vs equal-domain 6,000',
    'equal_extended_vs_equal_base': 'Equal-domain 18,000 vs equal-domain 6,000',
}


def _read(workspace, path):
    return json.loads((workspace / path).read_text(encoding='utf-8'))


def _source(label, path):
    return {'label': label, 'path': str(path)}


def _text(key, label):
    return {'key': key, 'label': label, 'type': 'text'}


def _number(key, label, digits, *, unit=None, direction=None, context=False):
    column = {'key': key, 'label': label, 'type': 'number', 'digits': digits}
    if unit:
        column['unit'] = unit
    if direction:
        column['direction'] = direction
    if context:
        column['role'] = 'context'
    return column


MODEL = _text('model', 'Model')
COHORT = _text('cohort', 'Cohort')
SPLIT = _text('split', 'Split')
SEED = _number('seed', 'Training seed', 0, context=True)
TRAIN_PX = _number('training_crop_px', 'Training crop', 0, unit='px', context=True)
INFER_PX = _number('inference_width_px', 'Inference width', 0, unit='px', context=True)
REGION = _text('region', 'Scored region')
UPDATES = _number('updates', 'Training updates', 0, context=True)
SLIDES = _number('slides', 'Source slides', 0, context=True)
FIELDS = _number('fields', 'Fields', 0, context=True)
GROUPS = _number('groups', 'Source groups', 0, context=True)
FORWARD_TIME = _number('median_forward_ms', 'Median forward time', 2, unit='ms', direction='lower')
TRAIN_GPU_HOURS = _number('training_gpu_hours', 'Training GPU-hours', 2, direction='lower')
POOLING_METRICS = (
    _number('lpips', 'LPIPS', 4, direction='lower'),
    _number('psnr', 'PSNR', 3, unit='dB', direction='higher'),
    _number('ssim', 'SSIM', 4, direction='higher'),
    _number('mae', 'RGB MAE', 4, direction='lower'),
    _number('delta_e76', 'ΔE76', 3, direction='lower'),
)
CONTROL_METRICS = (
    *POOLING_METRICS[:2],
    _number('dab_spatial_mae', 'Spatial DAB MAE', 6, unit='OD', direction='lower'),
    _number('dab_mean_mae', 'Mean DAB MAE', 6, unit='OD', direction='lower'),
    _number('dab_mean_pred', 'Mean predicted DAB', 6, unit='OD'),
    _number('dab_mean_reference', 'Mean reference DAB', 6, unit='OD'),
)
RGB_METRICS = (
    POOLING_METRICS[0],
    _number('rgb_psnr', 'RGB PSNR', 3, unit='dB', direction='higher'),
    _number('rgb_ssim', 'RGB SSIM', 4, direction='higher'),
    _number('rgb_mae', 'RGB MAE', 4, direction='lower'),
)
CROP_METRICS = (
    *RGB_METRICS,
    _number('hematoxylin_pixel_mae', 'Pixelwise hematoxylin MAE', 6, unit='OD', direction='lower'),
    _number('hematoxylin_mean_mae', 'Mean hematoxylin MAE', 6, unit='OD', direction='lower'),
    _number('eosin_pixel_mae', 'Pixelwise eosin MAE', 6, unit='OD', direction='lower'),
    _number('eosin_mean_mae', 'Mean eosin MAE', 6, unit='OD', direction='lower'),
)


def _group(group_id, title, description, columns, rows, defaults, filters, labels, *, initial=None,
           scale_by=None, zero_reference=(), intervals=None, shared_scales=()):
    group = {'id': group_id, 'title': title, 'description': description, 'columns': list(columns),
             'rows': rows, 'defaultMetrics': list(defaults), 'filters': list(filters),
             'rowLabels': list(labels), 'defaultColumns': list(labels)}
    if initial:
        group['defaultFilters'] = initial
    if scale_by:
        group['scaleBy'] = scale_by
    if zero_reference:
        group['zeroReference'] = list(zero_reference)
    if intervals:
        group['intervals'] = intervals
    if shared_scales:
        group['sharedScales'] = [list(keys) for keys in shared_scales]
    return group


def _marker_pooling(workspace):
    rows = []
    for pair in _read(workspace, POOLING_MATCHES)['comparisons']:
        row = dict(model=MODELS[pair['model']], cohort=pair['dataset'], marker=pair['marker'],
                   fields=pair['samples'])
        for stage in ('baseline', 'pooled', 'delta'):
            row.update({f'{stage}_{column["key"]}': pair[stage][column['key']]
                        for column in POOLING_METRICS})
        rows.append(row)
    columns = [MODEL, COHORT, _text('marker', 'Marker'), FIELDS]
    for column in POOLING_METRICS:
        for stage, label in (('baseline', 'Separate'), ('pooled', 'Pooled'), ('delta', 'Δ')):
            columns.append({**column, 'key': f'{stage}_{column["key"]}',
                            'label': f'{column["label"]} · {label}'})
    return _group(
        'marker-pooling', 'Marker-specific pooling',
        '90 matched test comparisons across ten methods and nine cohort–marker tracks. '
        'HER2 pooling used BCI, MIST and IHC4BC. ER, PR and Ki67 pooling used MIST and IHC4BC. '
        'The difference (Δ) is pooled minus separate on identical 256 px center crops.',
        columns, rows, ('baseline_lpips', 'pooled_lpips', 'delta_lpips'),
        ('cohort', 'marker', 'model'), ('model', 'cohort', 'marker'),
        shared_scales=tuple((f'baseline_{column["key"]}', f'pooled_{column["key"]}') for column in POOLING_METRICS),
        zero_reference=tuple(f'delta_{column["key"]}' for column in POOLING_METRICS),
    )


def _control_pooling_differences(workspace):
    metrics = {column['key']: column for column in CONTROL_METRICS}
    rows = []
    records = _read(workspace, POOLING_RESULTS / 'pooling_contrasts.json')['metrics']
    for record in sorted(records, key=lambda row: (
            row['cohort'] != 'IHC4BC', list(POOLING_CONTRASTS).index(row['contrast']))):
        low, high = record['source_group_bootstrap_95'] or (None, None)
        metric = metrics[record['metric']]
        rows.append({
            'model': MODELS[record['architecture']], 'cohort': record['cohort'],
            'contrast': POOLING_CONTRASTS[record['contrast']], 'metric': metric['label'],
            'unit': metric.get('unit', 'Unitless'), 'favorable': metric['direction'].capitalize(),
            'groups': record['groups'], 'difference': record['mean_difference'], 'low': low, 'high': high,
            **{f'seed_{seed}': score for seed, score in record['per_seed_mean'].items()},
        })
    return _group(
        'pooling-contrasts', 'Controlled HER2 contrasts',
        'Differences are the first arm minus the second, paired by training seed and evaluation group. '
        '95% intervals resample source groups with the three fitted seeds held fixed. '
        'BCI groups are individual tiles and have no source-group interval.',
        (MODEL, COHORT, _text('contrast', 'Training contrast'), _text('metric', 'Endpoint'),
         _text('unit', 'Unit'), _text('favorable', 'Favorable score direction'), GROUPS,
         _number('difference', 'Mean difference', 6), _number('low', '95% interval low', 6),
         _number('high', '95% interval high', 6), _number('seed_42', 'Seed 42 difference', 6),
         _number('seed_1042', 'Seed 1042 difference', 6), _number('seed_2042', 'Seed 2042 difference', 6)),
        rows, ('difference',), ('cohort', 'contrast', 'model', 'metric'),
        ('model', 'cohort', 'contrast', 'metric'), initial={'metric': 'LPIPS'}, scale_by='metric',
        zero_reference=('difference', 'low', 'high', 'seed_42', 'seed_1042', 'seed_2042'),
        intervals={'difference': ['low', 'high']},
    )


def _control_pooling_runs(workspace):
    paths = (workspace / POOLING_RESULTS / 'pooling').glob('*/evaluation.json')
    records = sorted((_read(workspace, path) for path in paths),
                     key=lambda row: (row['design']['arch'] != 'unet', row['design']['seed'],
                                      list(POOLING_ARMS).index(row['design']['arm'])))
    if len(records) != 18:
        raise ValueError(f'Expected 18 controlled pooling runs, found {len(records)}')
    rows = []
    for record in records:
        design = record['design']
        for update, result in sorted(record['outputs'].items(), key=lambda item: int(item[0])):
            draws = design['draws_by_update'][update]
            for split in SPLITS:
                for cohort in ('IHC4BC', 'MIST', 'BCI'):
                    scores = result['evaluations'][f'{split}/{cohort}']
                    rows.append(dict(
                        model=MODELS[design['arch']], seed=design['seed'], arm=POOLING_ARMS[design['arm']],
                        updates=int(update), split=SPLITS[split], cohort=cohort, groups=scores['groups'],
                        fields=scores['tiles'], **{f'draws_{name.lower()}': draws.get(name, 0)
                                                  for name in ('IHC4BC', 'MIST', 'BCI')},
                        **{column['key']: scores[column['key']] for column in CONTROL_METRICS},
                    ))
    return _group(
        'pooling-runs', 'Controlled HER2 runs and exposure',
        '18 unique runs across two architectures, three training arms and three seeds. '
        'The six equal-domain runs each contribute a 6,000-update and an 18,000-update checkpoint. '
        'Each checkpoint was scored on all three cohort splits shown below. Scores weight source groups equally.',
        (MODEL, _text('arm', 'Training arm'), SEED, UPDATES, COHORT, SPLIT, GROUPS, FIELDS,
         *CONTROL_METRICS,
         *(_number(f'draws_{name.lower()}', f'{name} training draws', 0) for name in ('IHC4BC', 'MIST', 'BCI'))),
        rows, ('lpips', 'dab_spatial_mae'), ('cohort', 'split', 'arm', 'model', 'seed', 'updates'),
        ('model', 'arm', 'seed', 'updates', 'cohort', 'split'),
        initial={'split': 'Test', 'cohort': 'IHC4BC'},
    )


def _pooling(workspace):
    return {
        'id': 4, 'title': 'Breast dataset pooling',
        'summary': 'Pooling lowered LPIPS in 33 of 90 comparisons. In the controlled IHC4BC HER2 study, '
                   'the LPIPS gains fell below 0.001 for both architectures after matching IHC4BC training draws.',
        'groups': [_marker_pooling(workspace), _control_pooling_differences(workspace),
                   _control_pooling_runs(workspace)],
        'notes': [
            'The marker-specific comparison uses validation-selected checkpoints at seed 42. A pooled '
            'checkpoint can contribute to multiple cohorts, and training recipes share test fields.',
            'Controlled checkpoints use fixed optimizer updates and a global batch of 24. At 6,000 updates '
            'the IHC4BC-only, tile-proportional and equal-domain arms drew 144,000, 98,400 and 48,000 '
            'IHC4BC tiles, respectively. The 18,000-update equal-domain arm also drew 144,000 IHC4BC tiles.',
            'Spatial DAB MAE compares mean-centered 4 × 4 optical-density grids. It is an image-derived '
            'measure of chromogen agreement. The source-group intervals for IHC4BC spatial DAB MAE span zero '
            'in both matched comparisons.',
        ],
        'sources': [
            _source('Marker-specific matched scores', POOLING_MATCHES),
            _source('Controlled paired HER2 contrasts', POOLING_RESULTS / 'pooling_contrasts.json'),
            _source('Controlled checkpoint evaluations', POOLING_RESULTS / 'pooling'),
        ],
    }


def _crop_run_order(item):
    model, seed, width = item[0].split('/')
    return model, int(width), int(seed)


def _crop_region(region):
    return 'Center 256 px' if region == 'center256' else 'Full field area-pooled to 256 px'


def _crop_scores(report, updates, average_seeds):
    conditions = {}
    for run, scores in sorted(report['score_tables'].items(), key=_crop_run_order):
        model, seed, train_px = run.split('/')
        run_cost = report['validation_by_update_and_logged_training_gpu_hours'][run]
        for condition, summary in scores.items():
            split, infer_px, region = condition.split('/')
            key = model, int(train_px), int(infer_px), split, region
            row = dict(model=MODELS[model], seed=int(seed), training_crop_px=int(train_px),
                       inference_width_px=int(infer_px), split=SPLITS[split], region=_crop_region(region),
                       slides=summary['slides'], fields=summary['fields'], updates=updates,
                       median_forward_ms=summary['median_forward_ms'],
                       training_gpu_hours=run_cost['measured_training_gpu_hours'], **summary['slide_macro'])
            conditions.setdefault(key, []).append(row)
    rows = []
    average_keys = [column['key'] for column in (*CROP_METRICS, FORWARD_TIME, TRAIN_GPU_HOURS)]
    for key in sorted(conditions, key=lambda key: (key[3] != 'test', key[4] != 'center256', *key[:3])):
        subset = conditions[key]
        if average_seeds:
            first = {key: value for key, value in subset[0].items() if key != 'seed'}
            rows.append({**first, **{key: mean(row[key] for row in subset) for key in average_keys}})
        else:
            rows.extend(subset)
    return rows


def _crop_score_group(report, *, mosaic=False, average_seeds=False):
    if mosaic:
        group_id, title, updates = 'finland-mosaic', 'Finland 2048 px extension', 5000
        description = 'Two one-seed NAFNet runs trained for 5,000 updates on the same registered neighborhoods. '
    elif average_seeds:
        group_id, title, updates = 'finland-context', 'Finland patch and inference widths', 20000
        description = '12 fresh NAFNet and Restormer runs. Every value weights the two seeds and source slides equally. '
    else:
        group_id, title, updates = 'finland-by-seed', 'Finland scores by training seed', 20000
        description = 'Every fixed 20,000-update checkpoint from the 12 native-tile runs, shown separately by seed. '
    description += ('At 0.353 µm/px, inference crops were centered on the same fields. Center scores use identical '
                    '256 px target crops. Whole-field scores first area-pool the predicted and reference RGB images.')
    seed_columns = () if average_seeds else (SEED,)
    seed_keys = () if average_seeds else ('seed',)
    return _group(
        group_id, title, description,
        (MODEL, *seed_columns, TRAIN_PX, INFER_PX, SPLIT, REGION, UPDATES, SLIDES, FIELDS,
         *CROP_METRICS, TRAIN_GPU_HOURS, FORWARD_TIME),
        _crop_scores(report, updates, average_seeds), ('lpips', 'rgb_psnr', 'hematoxylin_pixel_mae'),
        ('split', 'region', 'model', 'training_crop_px', 'inference_width_px', *seed_keys),
        ('model', 'training_crop_px', 'inference_width_px', *seed_keys, 'split', 'region'),
        initial={'split': 'Test', 'region': 'Center 256 px'},
    )


def _crop_interactions(workspace):
    rows = []
    metrics = {column['key']: column for column in CROP_METRICS}
    with (workspace / INTERACTIONS).open(newline='', encoding='utf-8') as stream:
        for source in csv.DictReader(stream):
            metric = metrics[source['metric']]
            rows.append(dict(
                study=CROP_STUDIES[int('mosaic' in source['study'])], model=MODELS[source['model']],
                comparison=f'{source["wide_training_px"]} vs {source["narrow_training_px"]} px',
                metric=metric['label'], unit=metric.get('unit', 'Unitless'),
                favorable=metric['direction'].capitalize(), slides=int(source['source_slides']),
                narrow=float(source['narrow_inference_delta']), wide=float(source['wide_inference_delta']),
                interaction=float(source['interaction']), low=float(source['interaction_ci95_lower']),
                high=float(source['interaction_ci95_upper']),
                favorable_slides=int(source['favorable_interaction_slides']),
                loo_min=float(source['leave_one_slide_out_min']), loo_max=float(source['leave_one_slide_out_max']),
            ))
    return _group(
        'crop-interactions', 'Patch size × inference width interaction',
        'The training-crop difference is larger minus smaller at a fixed inference width. The interaction '
        'subtracts that difference at 256 px inference from the difference at the largest inference width. '
        'Intervals use 100,000 paired source-slide bootstrap replicates after averaging seeds within each slide.',
        (_text('study', 'Study'), MODEL, _text('comparison', 'Training crops'), _text('metric', 'Endpoint'),
         _text('unit', 'Unit'), _text('favorable', 'Favorable score direction'), SLIDES,
         _number('narrow', 'Difference at narrow inference', 6),
         _number('wide', 'Difference at widest inference', 6), _number('interaction', 'Interaction', 6),
         _number('low', '95% interval low', 6), _number('high', '95% interval high', 6),
         _number('favorable_slides', 'Slides with favorable interaction', 0),
         _number('loo_min', 'Leave-one-slide-out minimum', 6), _number('loo_max', 'Leave-one-slide-out maximum', 6)),
        rows, ('interaction',), ('study', 'model', 'metric'), ('model', 'comparison', 'metric'),
        initial={'metric': 'LPIPS'}, scale_by='metric',
        zero_reference=('narrow', 'wide', 'interaction', 'low', 'high', 'loo_min', 'loo_max'),
        intervals={'interaction': ['low', 'high']},
    )


def _crop_contrasts(reports):
    rows = []
    metrics = {column['key']: column for column in CROP_METRICS}
    for study, report in zip(CROP_STUDIES, reports):
        for comparison, conditions in report['paired_contrasts'].items():
            model, widths = comparison.split('/')
            wider, narrower = widths.split('-')
            for condition, values in conditions.items():
                split, infer_px, region = condition.split('/')
                if split != 'test' or region != 'center256':
                    continue
                for key, difference in values['mean_delta'].items():
                    metric = metrics[key]
                    per_seed = values['per_seed_slide_delta']
                    seed_means = {f'seed_{seed}': mean(slide[key] for slide in slides.values())
                                  for seed, slides in per_seed.items()}
                    rows.append(dict(
                        study=study, model=MODELS[model], comparison=f'{wider} vs {narrower} px',
                        inference_width_px=int(infer_px), metric=metric['label'],
                        unit=metric.get('unit', 'Unitless'), favorable=metric['direction'].capitalize(),
                        slides=len(next(iter(per_seed.values()))), difference=difference,
                        seed_42=seed_means['seed_42'], seed_1042=seed_means.get('seed_1042'),
                    ))
    return _group(
        'crop-contrasts', 'Paired test differences by inference width',
        'All training-crop pairs evaluated on the same central 256 px test regions. A difference is larger '
        'minus smaller training crop. Each seed weights source slides equally.',
        (_text('study', 'Study'), MODEL, _text('comparison', 'Training crops'), INFER_PX,
         _text('metric', 'Endpoint'), _text('unit', 'Unit'), _text('favorable', 'Favorable score direction'),
         SLIDES, _number('difference', 'Mean difference', 6), _number('seed_42', 'Seed 42 difference', 6),
         _number('seed_1042', 'Seed 1042 difference', 6)),
        rows, ('difference', 'seed_42', 'seed_1042'), ('study', 'model', 'comparison', 'inference_width_px', 'metric'),
        ('model', 'comparison', 'inference_width_px', 'metric'), initial={'metric': 'LPIPS'}, scale_by='metric',
        zero_reference=('difference', 'seed_42', 'seed_1042'),
    )


def _crop_compute(reports):
    rows = []
    for study, report in zip(CROP_STUDIES, reports):
        runs = report['validation_by_update_and_logged_training_gpu_hours']
        for run, record in sorted(runs.items(), key=_crop_run_order):
            model, seed, train_px = run.split('/')
            rows.extend(dict(study=study, model=MODELS[model], seed=int(seed), training_crop_px=int(train_px),
                             **entry) for entry in record['curve'])
    return _group(
        'crop-validation', 'Validation trajectory and compute',
        'Training-log validation points for all 14 Finland runs. Logged GPU-hours at each validation point can '
        'omit partial intervals before restart. The scores view reports complete training-phase totals per run.',
        (_text('study', 'Study'), MODEL, SEED, TRAIN_PX, _number('step', 'Update', 0, context=True),
         _number('validation_lpips', 'Validation LPIPS', 4, direction='lower'),
         _number('validation_psnr', 'Validation PSNR', 3, unit='dB', direction='higher'),
         _number('logged_training_gpu_hours', 'Logged training GPU-hours', 3, direction='lower'),
         _number('peak_cuda_memory_gb', 'Peak allocated GPU memory', 2, unit='GB', direction='lower'),
         _number('tile_draws', 'Tile draws', 0), _number('target_pixels', 'Supervised pixels', 0)),
        rows, ('validation_lpips', 'logged_training_gpu_hours'), ('study', 'model', 'seed', 'training_crop_px', 'step'),
        ('model', 'study', 'training_crop_px', 'seed', 'step'),
    )


def _crop_pilot(workspace):
    rows = []
    for model, record in _read(workspace, CROP_PILOT)['models'].items():
        for scored_width, contexts in record['regions'].items():
            for context, values in contexts.items():
                reflected = context.startswith('reflected')
                rows.append(dict(
                    model=MODELS[model], scored_width_px=int(scored_width),
                    context='Reflected from 256 px' if reflected else 'Measured surrounding tissue',
                    inference_width_px=int(context[-3:]), cases=len(values['per_case']),
                    median_forward_ms=values['median_forward_ms'], peak_memory_mb=values['max_memory_bytes'] / 1e6,
                    delta_lpips=values['delta_from_256']['lpips'], **values['case_macro'],
                ))
    return _group(
        'her2match-context', 'Frozen HER2Match inference pilot',
        'Four fixed checkpoints were evaluated on 60 fields from five equally weighted test author cases. '
        'Inference spans 256, 384 and 512 px at 0.46 µm/px. A fourth arm reflects the same 256 px input out '
        'to 512 px. LPIPS differences use the measured 256 px arm at the same scored width as the reference.',
        (MODEL, _text('context', 'Input context'), INFER_PX,
         _number('scored_width_px', 'Scored center', 0, unit='px', context=True),
         _number('cases', 'Author cases', 0, context=True), *RGB_METRICS,
         _number('dab_pixel_mae', 'Pixelwise DAB MAE', 6, unit='OD', direction='lower'),
         _number('dab_mean_mae', 'Mean DAB MAE', 6, unit='OD', direction='lower'),
         _number('delta_lpips', 'LPIPS difference vs 256 px', 5, direction='lower'), FORWARD_TIME,
         _number('peak_memory_mb', 'Peak allocated GPU memory', 2, unit='MB', direction='lower')),
        rows, ('lpips', 'delta_lpips', 'median_forward_ms'), ('model', 'context', 'inference_width_px', 'scored_width_px'),
        ('model', 'context', 'inference_width_px', 'scored_width_px'), initial={'scored_width_px': 256},
        zero_reference=('delta_lpips',),
    )


def _crop(workspace):
    native, mosaic = (_read(workspace, path) for path in (CROP_NATIVE, CROP_MOSAIC))
    return {
        'id': 5, 'title': 'Patch size and inference context',
        'summary': 'Wider training crops improved Finland LPIPS most when inference also used a wider field. '
                   'The 2048 px extension showed opposite changes at narrow and wide inference. '
                   'The LPIPS ordering of four frozen HER2Match models held at all measured widths.',
        'groups': [_crop_score_group(native, average_seeds=True), _crop_score_group(native),
                   _crop_score_group(mosaic, mosaic=True), _crop_interactions(workspace),
                   _crop_contrasts((native, mosaic)), _crop_compute((native, mosaic)), _crop_pilot(workspace)],
        'notes': [
            'The native Finland runs matched 20,000 optimizer updates, crop centers and draws. A 1024 px crop '
            'contains 16 times the input and supervised pixels of a 256 px crop. The 2048 px extension used a '
            'separate neighborhood subset and a shorter 5,000-update budget.',
            'The main and extension test evaluations each use a common panel of 192 fields across 12 source '
            'slides within that study. Slide-bootstrap intervals describe variation among those slides '
            'conditional on the fitted checkpoints. Animal linkage is unavailable.',
            'The frozen HER2Match pilot changes inference context while holding weights fixed. Its timing and '
            'memory values were recorded on an NVIDIA RTX 5000 Ada Generation GPU.',
        ],
        'sources': [
            _source('Finland native training report', CROP_NATIVE), _source('Finland 2048 px extension report', CROP_MOSAIC),
            _source('Paired source-slide interaction summaries', INTERACTIONS),
            _source('Frozen HER2Match inference report', CROP_PILOT),
        ],
    }


def build(workspace: Path) -> list[dict]:
    return [_pooling(workspace), _crop(workspace)]
