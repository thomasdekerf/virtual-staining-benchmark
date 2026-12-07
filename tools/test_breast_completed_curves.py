"""Exact points, source boundaries, complete CSVs and scientific preservation."""
import copy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import breast_completed_curves as m


class CompletedCurves(unittest.TestCase):
    def rows(self):
        value=m.load_input();out={}
        for rid,row in value['runs'].items():
            out[rid]=dict(id=rid,model=row['model'],datasets=[row['dataset']],marker=row['marker'],source_sha256=row['source_sha256'],checkpoint_sha256=row['checkpoint_sha256'],native_adequacy_verified=True,training_complete=True,evaluation_complete=True,
                evaluations=[dict(id='val',split='val',n=row['full_validation_count'],rankable=True,checkpoint_sha256=row['checkpoint_sha256'],metrics={'lpips':.2})],curves={},gallery=[{'old':'preserve image'}],distributions={'old':'preserve'},sources=[{'old':'preserve'}])
        return out

    def test_exact_eight_histories_points_and_csvs(self):
        value=m.load_input();self.assertEqual(set(value['runs']),m.RUN_IDS)
        self.assertEqual(sum(sum(row['curve_counts'].values())for row in value['runs'].values()),10209)
        for rid,row in value['runs'].items():
            full=m.curves_from_history(row['history_jsonl']);self.assertEqual(m.displayed(full),row['display_curves']);self.assertEqual(hashlib.sha256(m.csv_bytes(full)).hexdigest(),row['csv_sha256']);self.assertNotIn('val/samples',full)
            self.assertEqual(row['curve_axis'],'step')

    def test_bad_input_bytes_symlinks_and_inner_history_fail_closed(self):
        with TemporaryDirectory()as d:
            root=Path(d);path=root/'curves.json';path.write_text('{}')
            with patch.object(m,'INPUT',path),self.assertRaises(ValueError):m.load_input()
            alias=root/'alias';alias.symlink_to(m.INPUT)
            with patch.object(m,'INPUT',alias),self.assertRaises(ValueError):m.load_input()
            value=m.load_input();value['runs'][m.DCL]['history_sha256']='0'*64;path.write_text(json.dumps(value))
            with patch.object(m,'INPUT',path),patch.object(m,'INPUT_SHA',m.sha(path)),self.assertRaises(ValueError):m.load_input()

    def test_only_exact_qualified_dataset_marker_selected_lineage(self):
        for mutate in [lambda r:r.update(marker='HER2'),lambda r:r.update(model='pix2pix'),lambda r:r.update(checkpoint_sha256='0'*64),lambda r:r.update(source_sha256='0'*64),lambda r:r.update(native_adequacy_verified=False),lambda r:r['evaluations'][0].update(n=10)]:
            run=self.rows()[m.DCL];mutate(run)
            with self.subTest(mutate=mutate),self.assertRaises(ValueError):m.integrate_run(run)

    def test_import_changes_no_scores_gallery_distribution_or_existing_sources(self):
        rows=self.rows();data={'runs':list(rows.values())+[dict(id='unrelated',curves={'dense':[[1,.2]]},evaluations=[{'old':'whole object'}])]};old=copy.deepcopy(data)
        result=m.integrate(data);self.assertEqual(result['new_scientific_evaluations'],0)
        for before,after in zip(old['runs'],data['runs']):
            self.assertEqual(before['evaluations'],after['evaluations'])
            if before['id']in m.RUN_IDS:
                self.assertEqual(before['gallery'],after['gallery']);self.assertEqual(before['distributions'],after['distributions']);self.assertEqual(after['sources'][0],before['sources'][0]);self.assertTrue(after['has_curves'])
            else:self.assertEqual(before,after)
        again=copy.deepcopy(data);m.integrate(data);self.assertEqual(data,again)

    def test_status_copy_and_existing_whole_curves_are_checked(self):
        row=m.integrate_run(self.rows()[m.DCL]);known={m.DCL:row,'old':{'id':'old','curves':{'a':[[1,2]]}}};before=copy.deepcopy(known);view=m.status_view(known)
        self.assertEqual(known,before);self.assertEqual(view[m.DCL]['curves'],{});self.assertEqual(view[m.DCL]['evaluations'],known[m.DCL]['evaluations']);self.assertEqual(view['old'],known['old'])
        tag=next(iter(row['curves']));row['curves'][tag][0][1]+=1
        with self.assertRaises(ValueError):m.integrate_run(row)
        with self.assertRaises(ValueError):m.status_view(known)

    def test_complete_CSVs_repeat_identically_and_existing_files_are_never_overwritten(self):
        with TemporaryDirectory()as d:
            site=Path(d);first=m.write_downloads(site);before={p.name:p.read_bytes()for p in (site/'dist/downloads').iterdir()};self.assertEqual(len(first),8)
            self.assertEqual(m.write_downloads(site),first);self.assertEqual(before,{p.name:p.read_bytes()for p in (site/'dist/downloads').iterdir()})
            path=site/'dist/downloads'/f'{m.DCL}_curves.csv';path.write_text('changed')
            with self.assertRaises(ValueError):m.write_downloads(site)
            self.assertEqual(path.read_text(),'changed')

    def test_display_reduces_only_to_actual_recorded_points(self):
        full={'train/loss':[[i,float(i*i)]for i in range(1001)]};shown=m.displayed(full)['train/loss'];self.assertEqual(len(shown),700);self.assertEqual(shown[0],full['train/loss'][0]);self.assertEqual(shown[-1],full['train/loss'][-1]);self.assertTrue(all(p in full['train/loss']for p in shown))
        for text in ['{"step":1,"train":{"loss":0.1}}\n{"step":1,"train":{"loss":0.2}}','{"step":1,"train":{"loss":NaN}}']:
            with self.assertRaises(ValueError):m.curves_from_history(text)

    def test_missing_or_duplicate_owner_cannot_be_a_full_scope_refresh(self):
        rows=list(self.rows().values())
        for candidate in [rows[:-1],rows+[copy.deepcopy(rows[0])]]:
            with self.assertRaises(ValueError):m.integrate({'runs':candidate})


if __name__=='__main__':unittest.main()
