"""Reconcile public result files and export reviewed, unranked coverage notes."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from publication_validation import require
from mist_er_scientific_hold import effective_rankable, evaluation_held


SITE = Path(__file__).resolve().parents[1]
RECENT_REVIEW = 'artifacts/recent_i2i_all_20261129/publication_review.json'
NATIVE_REVIEW = 'artifacts/recent_i2i_all_20261129/publication_native_horizon_supplement.json'
HEMIT_REVIEW_DIR = 'artifacts/hemit_expansion_20261127/review'
SCHEMA = 'virtual-staining-coverage-audit-v1'
DATASET_IDS = {'ORION': 'orion', 'Finland': 'finland', 'DermaRepo': 'skin', 'HEMIT': 'hemit_dataset'}
VARIANTS = {
    'm2plgan': 'M2PL-GAN · BCI recipe at 256 px',
    'pixrestore': 'PixRestore-S · standard flow stage, four sampling steps at 256 px',
    'virtues_m2': 'VirTues-M2 · released frozen ViT-L and paired marker decoder',
}


def load(path):
    return json.loads(path.read_text())


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_public_inventory(dist, index, details):
    """Verify every evaluation and data availability flag across public surfaces."""
    csv_keys = ('run_id', 'model', 'dataset', 'marker', 'split', 'protocol', 'tiles', 'rankable')
    expected = defaultdict(list)
    for row in index['runs']:
        detail = details[row['id']]
        require(all(row[key] == detail[key] for key in ('id', 'model', 'datasets', 'evaluations')),
                'Run detail differs from index: ' + row['id'])
        require(row['has_curves'] == bool(detail['curves']) and row['image_count'] == len(detail['gallery'])
                and set(row['distribution_splits']) == set(detail['distributions']),
                'Data availability differs from run detail: ' + row['id'])
        for result in row['evaluations']:
            key = (row['id'], row['name'], *(result[field] for field in ('dataset', 'marker', 'split', 'protocol')),
                   '' if result['n'] is None else str(result['n']), str(result['rankable']))
            expected[key].append(result['metrics'])

    with (dist / 'downloads/results.csv').open(newline='') as stream:
        reader = csv.DictReader(stream)
        metric_keys = set(reader.fieldnames) - set(csv_keys) - {'run_training_hours', 'comparison_rankable', 'scientific_hold_reason'}
        for row in reader:
            key = tuple(row[field] for field in csv_keys)
            candidates = expected[key]
            values = {metric: float(row[metric]) for metric in metric_keys if row[metric]}
            require(values in candidates, 'Unexpected or changed evaluation in results.csv: ' + str(key))
            candidates.remove(values)
            if 'comparison_rankable' in row:
                run = next(r for r in index['runs'] if r['id'] == row['run_id'])
                matches = [e for e in run['evaluations'] if e['dataset'] == row['dataset'] and e['marker'] == row['marker']
                           and e['split'] == row['split'] and e['protocol'] == row['protocol'] and ('' if e['n'] is None else str(e['n'])) == row['tiles']]
                require(matches and all(row['comparison_rankable'] == str(effective_rankable(run, e))
                        and row['scientific_hold_reason'] == (run['scientific_hold']['reason'] if evaluation_held(run, e) else '')
                        for e in matches), 'CSV scientific eligibility differs from reviewed validity metadata')
    require(not any(expected.values()), 'Evaluation rows are missing from results.csv')


def unresolved_recent(index, review, native_review, observation):
    indexed = {run['id'] for run in index['runs']}
    targets = {target['id']: target for target in observation['targets']}
    recipes = review['per_recipe']
    require(set(recipes) == set(native_review['rows']), 'Recent recipe and native horizon scopes differ')
    records = []
    for run_id, recipe in recipes.items():
        if not recipe['published_only_status_eligible'] or run_id in indexed:
            continue
        native = native_review['rows'][run_id]
        require(recipe['final_metrics_authorized_by_this_review'] is False
                and native['score_import_authorized'] is False, 'Separate score admission required')
        target = targets[recipe['task_id']]
        files = target['metadata']
        training_source = files['training_source.json']['data']
        require(training_source['source_sha256'] == recipe['source_sha256']
                and training_source['scientific_config_sha256'] == recipe['scientific_config_sha256'],
                'Recent run metadata differs from the reviewed source: ' + run_id)
        status = files['status.json']['data']
        report = files['final_evaluation.json']['data']
        counts = {split: recipe['expected_counts'][split] for split in ('val', 'test')}
        has_report = (report.get('source_sha256') == recipe['source_sha256']
                      and report.get('full_split_counts') == counts
                      and all(report.get('full_splits', {}).get(split, {}).get('n') == fields
                              for split, fields in counts.items()))
        minimum = native.get('full_data_native_horizon_steps', native.get('paper_standard_stage_minimum_updates'))
        records.append(dict(
            id=run_id, model=recipe['model'], dataset=DATASET_IDS.get(recipe['dataset'], recipe['dataset']),
            variant=VARIANTS[recipe['model']], observed_updates=status['step'], training_stopped=status['complete'],
            report_full_splits=has_report, split_fields=counts if has_report else {},
            reviewed_minimum_updates=minimum, rankable=False,
        ))
    return dict(reviewed=len(recipes), status_eligible=review['published_adaptation_status_eligible_tasks'],
                outside_published_scope=review['rejected_published_classification_tasks'],
                present=sum(recipe['published_only_status_eligible'] and run_id in indexed
                            for run_id, recipe in recipes.items()), additional_status_records=records)


def hemit_decisions(index, review):
    original = {row['model'] for row in index['hemit_campaign']['rows']}
    additions = {row['model'] for row in review['decisions']}
    catalog = {model['id'] for model in index['models']}
    require(original | additions == catalog and len(additions) == len(review['decisions'])
            and all(row['HEMIT_score_authorized'] is False for row in review['decisions']),
            'Supplemental HEMIT assessment must cover the remaining catalogue without granting scores')
    reasons = {
        'm2plgan': 'The paired objectives can operate on numerical fluorescence. The existing run stopped at 26,000 updates. The reviewed minimum is 46,500 updates with fresh validation patience.',
        'pixrestore': 'The standard flow and frozen-DINO objectives can transfer to numerical fluorescence. The existing run stopped at 100,000 updates. The reviewed minimum is 250,000 updates with fresh validation patience.',
        'sheafstain': 'The released DAB and late stain-feature objectives require chromogenic IHC targets. Numerical DAPI, CD3 and panCK cannot supply these targets.',
    }
    return dict(catalogued=len(catalog), original_review=len(original), decisions=[
        dict(model=row['model'], status=row['decision'], reason=reasons[row['model']])
        for row in review['decisions']
    ])


def build_audit(site, workspace, observation_path):
    dist = site / 'dist'
    index = load(dist / 'data/index.json')
    policy = load(site / 'tools/published-models.json')
    paths = dict(
        recipe_review=workspace / RECENT_REVIEW,
        native_horizon_review=workspace / NATIVE_REVIEW,
        training_observation=observation_path,
        hemit_scope_review=workspace / HEMIT_REVIEW_DIR / 'added49_HEMIT_compatibility_20261201.json',
    )
    hashes = {key: digest(path) for key, path in paths.items()}
    review, native, observation, hemit = (load(path) for path in paths.values())
    require(review['passed'] and hemit['passed'] and observation['read_only']
            and policy['supplemental_recipe_review_sha256'] == hashes['recipe_review']
            and native['publication_review_sha256'] == hashes['recipe_review']
            and hemit['original46_audit_sha256'] == digest(workspace / HEMIT_REVIEW_DIR / 'full_panel_audit.json'),
            'Saved coverage evidence does not bind to reviewed sources')
    require(set(policy['eligible_run_ids']) == {row['id'] for row in index['runs']},
            'The public index and approved recipe registry differ')
    details = {row['id']: load(dist / 'data/runs' / (row['id'] + '.json')) for row in index['runs']}
    verify_public_inventory(dist, index, details)
    return dict(schema=SCHEMA, benchmark_snapshot=index['snapshot'], evidence_observed=observation['captured_utc'],
                hemit_reviewed=hemit['reviewed_utc'], source_sha256=hashes,
                recent_runs=unresolved_recent(index, review, native, observation),
                hemit=hemit_decisions(index, hemit))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=SITE.parent)
    parser.add_argument('--observation', type=Path, required=True, help='Read-only recent-run metadata capture')
    args = parser.parse_args()
    report = build_audit(SITE, args.workspace, args.observation)
    target = SITE / 'dist/data/coverage-audit.json'
    target.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(target)
