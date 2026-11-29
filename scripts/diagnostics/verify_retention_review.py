"""Independent record arithmetic and artifact-link verification for this diagnostic."""
from datetime import datetime, timezone
from html.parser import HTMLParser
import hashlib
import json
from pathlib import Path
import shutil
import statistics

from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'artifacts/evaluations/segformer_retention_feasibility_20261025'


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []; self.sections = 0; self.images = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'section': self.sections += 1
        if tag == 'a': self.links.append(attrs['href'])
        if tag == 'img': self.images.append(attrs['src'])


def run():
    result = OUT / 'final_review_verification.json'
    assert not result.exists()
    a = read(OUT / 'analysis.json'); rows = read(OUT / 'records.json')
    damaged = [r for r in rows if not r['control']]
    controls = [r for r in rows if r['control']]
    assert len(damaged) == 144 and len(controls) == 12
    checks = 0
    for arm in ('frozen', 'control', 'matched'):
        for key in ('tp', 'fp', 'fn', 'tn'):
            assert sum(r['arms'][arm]['counts'][key] for r in damaged) == a['damaged'][arm]['counts'][key]
            checks += 1
        recall = []
        for sid in {r['source_id'] for r in damaged}:
            c = [r['arms'][arm]['counts'] for r in damaged if r['source_id'] == sid]
            recall.append(sum(x['tp'] for x in c) / sum(x['tp'] + x['fn'] for x in c))
        assert abs(statistics.mean(recall) - a['damaged'][arm]['source_macro_recall']) < 1e-12
        checks += 1
        for label, subset in [('damaged', damaged), ('controls', controls)]:
            for metric in ('whole_mse', 'outside_mse'):
                value = statistics.mean(r['arms'][arm]['repair'][metric] for r in subset)
                assert abs(value - a[label][arm]['repair'][metric]) < 1e-12
                checks += 1
    for row in rows:
        assert sum(row['region_pixels'].values()) == 512 * 512
        for name in ('swap_teacher_outside', 'remove_extra_outside'):
            assert row[name]['counts']['tp'] == row['arms']['matched']['counts']['tp']
    protocol = read(OUT / 'protocol.json')
    assert sha(OUT / 'protocol.json') == (OUT / 'protocol.sha256').read_text()
    assert protocol['script_sha256'] == sha(ROOT / 'scripts/diagnostics/diagnose_renderer_retention.py')
    assert read(OUT / 'supplementary_analysis.json')['script_sha256'] == sha(ROOT / 'scripts/diagnostics/summarize_retention_feasibility.py')
    parser = Links(); html = (OUT / 'index.html').read_text(encoding='utf-8'); parser.feed(html)
    assert parser.sections == 6 and len(parser.images) == 4
    for relative in parser.links + parser.images:
        assert '://' not in relative and (OUT / relative).is_file()
    for relative in parser.images:
        with Image.open(OUT / relative) as im:
            assert im.size == (2048, 1088)
            im.verify()
    for placeholder in ('MAIN_TABLE', 'INPUT_MSE', 'COMMON_TABLE', 'SOURCE_TABLE', 'GROUP_TABLE', 'DISTANCE_TABLE', 'INTERVENTION_TABLE', 'EXAMPLE_HTML', 'EVIDENCE_LINKS'):
        assert placeholder not in html
    before = read(OUT / 'iteration_before_diagnostic_decision.json')
    current = read(ROOT / 'docs/scratch_detector_iteration.json')
    changed = [k for k in current if current[k] != before.get(k)]
    assert set(changed) == {'next_iteration', 'last_completed_diagnostic'}
    assert not set(before) - set(current)
    size = sum(p.stat().st_size for p in OUT.rglob('*') if p.is_file())
    assert size < protocol['budget']['max_new_bytes']
    free = shutil.disk_usage(ROOT).free
    assert free > protocol['budget']['minimum_free_bytes']
    manifest = {str(p.relative_to(ROOT)): sha(p) for p in OUT.rglob('*') if p.is_file()}
    for name in ('diagnose_renderer_retention.py', 'summarize_retention_feasibility.py', 'render_retention_review.py', 'verify_retention_review.py'):
        path = ROOT / 'scripts/diagnostics' / name
        manifest[str(path.relative_to(ROOT))] = sha(path)
    record = {'created_utc': datetime.now(timezone.utc).isoformat(), 'status': 'passed_with_ui_preview_limit',
        'arithmetic_checks': checks, 'all_156_region_counts': True, 'all_312_intervention_tp_checks': True,
        'protocol_and_execution_script_hashes_unchanged': True,
        'local_report_links': len(parser.links), 'local_example_images': len(parser.images),
        'fixed_montages_visually_inspected': ['image-007_control', 'image-007_thin_bright', 'image-007_faint_dark', 'image-272_faint_bright'],
        'html_ui_preview': 'not_performed: browser URL policy denied file protocol; no alternate route attempted',
        'html_validation_scope': 'local parsing, links, placeholders, table/source counts and decoded image dimensions; not a browser layout verification',
        'registry_changed_keys': changed, 'mainline_and_candidate_registry_values_preserved': True,
        'new_directory_bytes_before_this_record': size, 'free_bytes_at_check': free,
        'training_updates': 0, 'detector_inference_calls': 0, 'downloads': 0,
        'artifact_hashes': manifest}
    result.write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in record.items() if k != 'artifact_hashes'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    run()
