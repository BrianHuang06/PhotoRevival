"""Check delivered links, archive and hashes after finalization."""
import hashlib, json, zipfile
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlparse, unquote

OUT = Path(__file__).resolve().parents[2]/'artifacts/evaluations/all_textures1024_20261112'

class Links(HTMLParser):
    def __init__(self):
        super().__init__(); self.refs=[]; self.images=0
    def handle_starttag(self, tag, attrs):
        attrs=dict(attrs)
        if tag=='img': self.images+=1
        for key in ['src','href']:
            if key in attrs: self.refs.append(attrs[key])

def main():
    local=Links(); local.feed((OUT/'index.html').read_text(encoding='utf-8'))
    for ref in local.refs:
        u=urlparse(ref)
        path=Path(unquote(u.path).lstrip('/')) if u.scheme=='file' else OUT/unquote(ref)
        assert path.is_file(), ref
    assert local.images==1488
    with zipfile.ZipFile(OUT/'all_texture_results.zip') as z:
        assert z.testzip() is None
        portable=Links(); portable.feed(z.read('index.html').decode('utf-8'))
        assert portable.images==1488
        for ref in portable.refs: assert ref in z.namelist(), ref
    done=json.loads((OUT/'completion.json').read_text(encoding='utf-8'))
    for key,path in [('archive',OUT/'all_texture_results.zip'),('gallery',OUT/'index.html'),('report',OUT.parents[2]/'docs/all_textures1024_20261112.md')]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==done[key+'_sha256']
    result=dict(passed=True,local_images=local.images,portable_images=portable.images,all_links_resolve=True,zip_crc_passed=True,delivery_hashes_passed=True)
    (OUT/'presentation_verification.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(result))

if __name__=='__main__':main()
