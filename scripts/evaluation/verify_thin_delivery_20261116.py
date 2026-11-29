"""Check delivered links and recorded report/gallery/visual integrity."""
import sys
from pathlib import Path
from html.parser import HTMLParser
from urllib.parse import urlparse, unquote
ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.evaluation.prepare_thin_expansion_20261116_v2 import p
OUT=p.OUT

class LinkCheck(HTMLParser):
    def handle_starttag(self,tag,attrs):
        attrs=dict(attrs)
        for key in ('src','href'):
            if key not in attrs:
                continue
            uri=attrs[key]
            path=Path(unquote(urlparse(uri).path).lstrip('/')) if uri.startswith('file:///') else OUT/uri
            assert path.exists(),str(path)

def main():
    completion=p.read(OUT/'completion.json')
    assert completion['report_sha256']==p.sha(ROOT/'docs/thin_expansion_20261116.md')
    assert completion['gallery_sha256']==p.sha(OUT/'comparison.html')
    content=(OUT/'comparison.html').read_text(encoding='utf-8')
    LinkCheck().feed(content)
    assert content.count('<article ')==370
    review=p.read(OUT/'visual_review.json')
    assert len(review['notes'])==92
    for cid,h in review['hashes'].items():
        assert p.sha(OUT/'visuals'/cid/'native.png')==h
    p.write(OUT/'delivery_verification.json',dict(passed=True,all_gallery_links_resolve=True,
        case_cards=370,reviewed_crops=92,completion_hashes_match=True))
    print('Delivery verified:370 case cards, all local links,92 reviewed crops and completion hashes.')

if __name__=='__main__':
    main()
