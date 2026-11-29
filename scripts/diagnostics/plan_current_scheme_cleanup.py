"""Create an explicit file-only deletion manifest; never deletes files."""
from pathlib import Path
import os, json, hashlib, collections
from html.parser import HTMLParser
from urllib.parse import unquote, urlparse

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT/'artifacts/maintenance/current_scheme_cleanup_20261103'
KEEP_DIRS = {
    'broad_mild500_20261102', 'expanded_real150_own_A_20261102',
    'more150_own_A_20261102', 'more200_own_A_20261102',
    'new_real50_own_A_20261103', 'scratch_examples3_own_A_20261103',
    'other_heavy_damage7_20261103', 'severe_cases16_20261103',
    'restoration_history_audit_20261103',
}
KEEP_FILES = {
    'artifacts/evaluations/normal_texture_pilot_20261102/hard/endpoint.pt',
    'artifacts/evaluations/normal_texture_pilot_20261102/hard/detector.json',
    'artifacts/evaluations/normal_texture_pilot_20261102/protocol.json',
    'models/checkpoints/telea_residual_pilot_20261018/A/final/head.pt',
    'models/weights/segformer_mit_b0_imagenet/config.json',
}
TEXT = {'.json', '.jsonl', '.csv', '.tsv', '.txt', '.md', '.html', '.yaml', '.yml', '.toml', '.log', '.py', '.ps1', '.js', '.cjs', '.css', '.svg'}
BINARY = {'.pt', '.pth', '.bin', '.safetensors', '.ckpt', '.pkl', '.onnx', '.zip', '.tar', '.gz', '.incomplete'}

class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.links = []
    def handle_starttag(self, tag, attrs):
        self.links += [v for k, v in attrs if k in ('src', 'href') and v]

def sha(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    protected = {(ROOT/p).resolve() for p in KEEP_FILES}
    # Preserve assets linked by retained galleries, including cross-directory originals.
    queue = []
    for name in KEEP_DIRS:
        folder = ROOT/'artifacts/evaluations'/name
        for p in folder.rglob('*'):
            if p.is_file():
                protected.add(p.resolve())
                if p.suffix == '.html': queue.append(p)
    visited = set()
    while queue:
        p = queue.pop()
        if p in visited: continue
        visited.add(p)
        parser = Links(); parser.feed(p.read_text(encoding='utf-8-sig'))
        for link in parser.links:
            if link.startswith(('http:', 'https:', 'data:', '#')): continue
            value = unquote(link.split('#')[0].split('?')[0])
            if value.startswith('file:///'): value = value[8:]
            target = (p.parent/value).resolve()
            if not target.is_relative_to(ROOT) or not target.is_file(): continue
            protected.add(target)
            if target.suffix == '.html': queue.append(target)
    roots = ['artifacts/evaluations', 'models/base', 'models/checkpoints', 'models/weights', 'third_party']
    files, totals = [], collections.Counter()
    for root in roots:
        for directory, dirs, names in os.walk(ROOT/root):
            dirs[:] = [d for d in dirs if d != '.git' and not (Path(directory)/d).is_symlink()]
            for name in names:
                p = Path(directory)/name
                if p.is_symlink() or p.resolve() in protected: continue
                rel = p.relative_to(ROOT).as_posix()
                suffix = p.suffix.lower()
                if root == 'third_party':
                    delete = suffix in BINARY
                elif root == 'artifacts/evaluations':
                    # Keep human annotations and input-only collections as data, not failed methods.
                    data_path = any(x in rel.lower() for x in ('annotation', 'manual_label', '/labels/', '/ground_truth/'))
                    delete = suffix not in TEXT and not data_path
                else:
                    delete = suffix not in TEXT
                if not delete: continue
                st = p.stat()
                files.append(dict(path=str(p.resolve()), relative=rel, bytes=st.st_size, mtime_ns=st.st_mtime_ns, reason='superseded_experiment_or_model'))
                totals[root] += st.st_size
    essential = [dict(path=str((ROOT/p).resolve()), sha256=sha(ROOT/p)) for p in sorted(KEEP_FILES)]
    doc = dict(root=str(ROOT), decision='Retain hard010 + Telea + A seed42, optional mild enhancement. Selected for current user workflow, not proven globally optimal.',
        current_gallery_directories=sorted(KEEP_DIRS), protected_files=len(protected), essentials=essential,
        preserved='Original datasets, user uploads/history, all project code, human annotations, textual experimental evidence and retained scheme gallery assets.',
        old_reports='Textual historical reports may reference deliberately removed outputs; they are evidence, not executable retained schemes.',
        files=files, count=len(files), bytes=sum(f['bytes'] for f in files), totals=dict(totals))
    (OUT/'deletion_manifest.json').write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding='utf-8')
    (OUT/'protected_paths.json').write_text(json.dumps(sorted(str(p) for p in protected), ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({k:v for k,v in doc.items() if k not in ('files','essentials')},ensure_ascii=False,indent=2))

if __name__ == '__main__': main()
