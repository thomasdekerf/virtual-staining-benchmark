"""Build and validate the aggregate manuscript experiment feed."""

import argparse
import json
import math
import re
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from experiment_results_123 import build as build_experiments_123
from experiment_results_45 import build as build_experiments_45


SITE = Path(__file__).resolve().parents[1]
FEED = Path('data/experiment-results.json')
SCHEMA = 'virtual-staining-experiments-v1'
IDENTIFIER = re.compile(r'^[a-z][a-z0-9_-]*$')
PRIVATE_PATH = re.compile(r'(?:^|\s)(?:/(?:Users|home|mnt|scratch|data|private|Volumes)/|[A-Za-z]:\\)')


def _check(condition, detail):
    if not condition:
        raise ValueError(f'Experiment feed: {detail}')


def _is_text(value):
    return isinstance(value, str) and bool(value.strip()) and not PRIVATE_PATH.search(value)


def validate_feed(feed):
    _check(feed.get('schema') == SCHEMA, 'unknown schema')
    experiments = feed.get('experiments', [])
    _check([experiment['id'] for experiment in experiments] == [1, 2, 3, 4, 5],
           'expected experiments 1–5 in order')
    counts = {}
    for experiment in experiments:
        prefix = f'experiment {experiment["id"]}'
        _check(all(_is_text(experiment.get(key)) for key in ('title', 'summary')), f'invalid {prefix} heading')
        _check(experiment.get('notes') and all(map(_is_text, experiment['notes'])), f'missing {prefix} notes')
        _check(experiment.get('sources'), f'missing {prefix} sources')
        for source in experiment['sources']:
            _check(_is_text(source.get('label')), f'invalid {prefix} citation')
            if 'path' in source:
                path = PurePosixPath(source['path'])
                _check(not path.is_absolute() and '..' not in path.parts
                       and path.parts and path.parts[0] in {'manuscript_nbe', 'artifacts', 'docs'},
                       f'unsafe {prefix} citation path')
            if 'url' in source:
                url = urlsplit(source['url'])
                _check(url.scheme == 'https' and url.hostname and '@' not in url.netloc,
                       f'invalid {prefix} citation URL')

        groups = experiment.get('groups', [])
        _check(groups and len({group['id'] for group in groups}) == len(groups), f'missing or duplicate {prefix} groups')
        counts[experiment['id']] = {}
        for group in groups:
            key = group['id']
            location = prefix + '/' + key
            _check(IDENTIFIER.fullmatch(key) and all(_is_text(group.get(field)) for field in ('title', 'description')),
                   f'invalid heading in {location}')
            columns = {column['key']: column for column in group['columns']}
            _check(columns and len(columns) == len(group['columns']), f'missing or duplicate columns in {location}')
            for name, column in columns.items():
                _check(IDENTIFIER.fullmatch(name) and _is_text(column.get('label')), f'invalid column in {location}')
                _check(column['type'] in {'text', 'number'}, f'unknown column type in {location}/{name}')
                _check(column.get('role') in {None, 'context'}, f'unknown column role in {location}/{name}')
                _check(column.get('direction') in {None, 'higher', 'lower'}, f'invalid direction in {location}/{name}')
                _check(type(column.get('digits', 3)) is int and 0 <= column.get('digits', 3) <= 15,
                       f'invalid precision in {location}/{name}')
            metrics = {name for name, column in columns.items()
                       if column['type'] == 'number' and column.get('role') != 'context'}
            context = columns.keys() - metrics
            for field, available in (('filters', columns.keys()), ('rowLabels', context),
                                     ('defaultColumns', context), ('defaultMetrics', metrics),
                                     ('zeroReference', metrics)):
                choices = group.get(field, [])
                _check(len(set(choices)) == len(choices) and set(choices) <= available,
                       f'invalid {field} in {location}')
            _check(group.get('scaleBy') is None or group['scaleBy'] in context, f'invalid plot partition in {location}')
            scaled = set()
            for keys in group.get('sharedScales', []):
                distinct = set(keys)
                _check(len(distinct) == len(keys) >= 2 and distinct <= metrics and not distinct & scaled,
                       f'invalid shared plot scale in {location}')
                scaled.update(distinct)

            rows = group['rows']
            _check(rows, f'no rows in {location}')
            for mean, bounds in group.get('intervals', {}).items():
                _check(len(set(bounds)) == 2 and mean not in bounds and {mean, *bounds} <= metrics,
                       f'invalid interval columns in {location}/{mean}')
                for row in rows:
                    low, high = map(row.get, bounds)
                    value = row.get(mean)
                    _check((low is None and high is None) or (None not in (low, value, high) and low <= value <= high),
                           f'invalid interval value in {location}/{mean}')
            for name, value in group.get('defaultFilters', {}).items():
                _check(name in group.get('filters', []) and any(row.get(name) == value for row in rows),
                       f'invalid default filter in {location}/{name}')
            for row in rows:
                _check(row.keys() <= columns.keys(), f'unknown row field in {location}')
                for name, value in row.items():
                    if value is None:
                        continue
                    valid = (type(value) in {int, float} and math.isfinite(value)
                             if columns[name]['type'] == 'number' else _is_text(value))
                    _check(valid, f'invalid row value in {location}/{name}')
            counts[experiment['id']][key] = len(rows)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workspace', type=Path, default=SITE.parent)
    parser.add_argument('--check', action='store_true', help='Verify the published feed matches the workspace sources.')
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    feed = {
        'schema': SCHEMA,
        'experiments': build_experiments_123(workspace) + build_experiments_45(workspace),
    }
    counts = validate_feed(feed)
    output = SITE / 'dist' / FEED
    payload = json.dumps(feed, ensure_ascii=False, allow_nan=False, separators=(',', ':')) + '\n'
    if args.check:
        _check(output.read_text(encoding='utf-8') == payload, 'checked-in snapshot differs from source export')
    else:
        output.write_text(payload, encoding='utf-8')
    for experiment, groups in counts.items():
        print(f'Experiment {experiment} | {len(groups)} evidence sets | {sum(groups.values()):,} rows')


if __name__ == '__main__':
    main()
