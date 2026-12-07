"""Ten original fixed-field BBDM HER2 display predictions; zero score authority."""
import copy
import hashlib
import json
from pathlib import Path
import shutil

INPUT = Path(__file__).resolve().parent / 'immutable_publication_inputs/native_bbdm_ihc_gallery_20261207.json'
INPUT_SHA = '8846c70f218e61fb28c0894b507e02d102a3f31febd7088a632a1e88392b25e8'
PROFILE = 'native_BBDM_IHC4BC_HER2_200steps_gallery_20261207_v1'
PREFIX = 'images/gallery_bbdm_ihc4bc_her2_20261207/'
CHECKPOINT = 'fdcaa43468ff558a4ed5f95aa54e3a29be81d0c8450718cf579ac502d757916d'
MANIFEST = '65e412bfc1f5fd841964ef44d09074ab373f66ac22647d7604f360f1479a6b07'
RUN = 'balance__bbdm_IHC4BC_HER2'


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()


def load_input():
    require(INPUT.is_file() and not INPUT.is_symlink() and sha(INPUT) == INPUT_SHA,
            'Exact reviewed native BBDM gallery packet required')
    value = json.loads(INPUT.read_text())
    require(value['schema'] == 'reviewed_native_BBDM_IHC4BC_HER2_gallery_v1' and value['profile'] == PROFILE,
            'Unknown native BBDM gallery profile')
    require(value['run_id'] == RUN and value['checkpoint_sha256'] == CHECKPOINT and value['manifest_sha256'] == MANIFEST,
            'Exact selected BBDM and original TEST cohort required')
    require((value['dataset_id'], value['marker'], value['split'], value['n'], value['crop_size'], value['geometry']) ==
            ('IHC4BC', 'HER2', 'test', 1804, 256, 'native_pixels'), 'Only original IHC4BC HER2 native TEST fields supported')
    require(value['selected_step'] == 4000 and value['selected_state'] == 'EMA' and value['native_steps'] == 200 and
            value['native_timesteps'] == 1000 and value['seed'] == 1042 and value['eta'] == 1., 'Native selected EMA/sampler required')
    require(value['source_HE_endpoint_only'] and not value['target_as_condition'] and value['native_loader_pixel_parity_with_original_gallery_all10'] and
            value['field_selection_output_independent'] and value['new_training'] is False and value['benchmark_scores_added'] == 0,
            'A qualitative export cannot change conditioning, cohort selection or scientific scores')
    require(value['native_field0_CPU_preserved'] and value['native_fields1_to9_CUDA'] and not value['cross_device_bitwise_claim'],
            'Original completed CPU pilot and per-field backend disclosure required')
    require(value['fixed_indices'] == list(range(10)) and set(value['fields']) == {str(i) for i in range(10)} and
            set(value['assets']) == {f'{i}.png' for i in range(10)}, 'Exact ten ordered original fields required')
    for key, row in value['fields'].items():
        require(row['index'] == int(key) and row['actual_NFE'] == 200 and row['device'] == ('CPU' if key == '0' else 'CUDA'),
                'Each field must retain its actual native sampler/backend')
        prediction = row['prediction']
        require(prediction['model'] == 'bbdm' and prediction['run_id'] == RUN and prediction['field_id'] == key and
                prediction['checkpoint_sha256'] == CHECKPOINT and prediction['url'] == PREFIX + key + '.png' and
                prediction['sha256'] == value['assets'][key + '.png']['sha256'], 'Exact selected-state image binding required')
    return value


def integrate(gallery):
    """Copy the gallery and fill only the existing BBDM IHC4BC HER2 slot."""
    value = load_input()
    out = copy.deepcopy(gallery)
    matches = [d for d in out['datasets'] if d['id'] == 'IHC4BC']
    require(len(matches) == 1, 'Original single IHC4BC gallery panel required')
    dataset = matches[0]
    require(dataset['marker'] == 'HER2' and dataset['split'] == 'test' and dataset['n'] == 1804 and
            dataset['manifest_sha256'] == MANIFEST and [f['index'] for f in dataset['fields']] == list(range(10)),
            'Original marker, cohort and ordered TEST fields required')
    models = [m for m in dataset['models'] if m['id'] == 'bbdm']
    require(len(models) == 1, 'Existing single BBDM model slot required')
    model = models[0]
    require(model == value['model'] or digest(model) == value['expected_model_before_sha256'],
            'Do not replace an available prediction from a different selected model')
    for field in dataset['fields']:
        row = value['fields'][field['id']]
        require(field['index'] == row['index'] and digest(field['input']) == row['input_record_sha256'] and
                digest(field['target']) == row['target_record_sha256'] and
                hashlib.sha256(str(field.get('source_id', '')).encode()).hexdigest() == row['source_id_sha256'] and
                hashlib.sha256(field['target_id'].encode()).hexdigest() == row['target_id_sha256'],
                'The native prediction must match the exact displayed input/reference field')
        matches = [p for p in field['predictions'] if p['model'] == 'bbdm']
        require(len(matches) == 1, 'Existing single BBDM prediction slot required')
        prediction = matches[0]
        require(prediction == row['prediction'] or (prediction.get('available') is False and digest(prediction) == row['expected_prediction_before_sha256']),
                'Do not overwrite a different available prediction')
        prediction.clear()
        prediction.update(copy.deepcopy(row['prediction']))
    model.clear()
    model.update(copy.deepcopy(value['model']))
    return out


def install_assets(dist, source_assets=None):
    """Install the ten exact PNGs, or verify their committed public copies."""
    dist = Path(dist)
    value = load_input()
    total = 0
    for relative, record in value['assets'].items():
        require(relative in {f'{i}.png' for i in range(10)}, 'Unexpected display file')
        target = dist / PREFIX / relative
        require(target.resolve().is_relative_to(dist.resolve()), 'Native asset destination escapes the site')
        if target.exists():
            require(target.is_file() and not target.is_symlink() and target.stat().st_size == record['bytes'] and sha(target) == record['sha256'],
                    'Committed native display asset differs from the original output')
        else:
            require(source_assets is not None, 'Missing committed native BBDM gallery image')
            source = Path(source_assets) / relative
            require(source.is_file() and not source.is_symlink() and source.stat().st_size == record['bytes'] and sha(source) == record['sha256'],
                    'Exact native BBDM output image required')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        total += record['bytes']
    return {'native_predictions': 10, 'display_assets': 10, 'asset_bytes': total, 'new_training': 0, 'score_changes': 0,
            'selected_checkpoint_sha256': CHECKPOINT, 'native_steps': 200, 'CPU_pilot_preserved': True,
            'native_render_completed_utc': value['native_render_completed_utc'], 'profile': PROFILE, 'input_sha256': INPUT_SHA}
