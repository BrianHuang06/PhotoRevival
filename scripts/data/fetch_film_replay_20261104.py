"""Fetch public research examples for numerical inference comparison on D drive."""
from pathlib import Path
import requests,re,json,hashlib,argparse
from urllib.parse import urljoin,unquote
OUT=Path('D:/PhotoRevivalData/datasets/film_replay_20261104')
URL='https://daniela997.github.io/FilmDamageSimulator/'
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--download',action='store_true');args=ap.parse_args()
    s=requests.Session();r=s.get(URL,timeout=60);r.raise_for_status()
    paths=list(dict.fromkeys(re.findall(r'(?:src|href)=["\']([^"\']+\.(?:png|jpg))["\']',r.text)))
    print('\n'.join(paths),flush=True)
    if not args.download:return
    OUT.mkdir(parents=True,exist_ok=True);records=[]
    # All full-resolution case images on the authors' research project page;
    # separate predicted masks, expert references, and published model outputs.
    for path in paths:
        if not path.startswith('./static/images/') and not path.startswith('static/images/'):continue
        name=Path(unquote(path)).name
        wanted={'damaged input.jpg','our_mask.png','restoration_lama.png','restoration_gt.jpg'}
        for case in ['cinestill50d_half_1','cinestill800t_half_1','cinestill800t_half_5']:
            wanted.update({f'input_{case}.jpg',f'target_{case}.jpg',f'{case}_mask.png',f'lama_{case}_mask.jpg'})
        if name not in wanted:continue
        dest=OUT/name
        if not dest.exists():
            q=s.get(urljoin(URL,path),timeout=120);q.raise_for_status();dest.write_bytes(q.content)
        records.append(dict(file=name,url=urljoin(URL,path),bytes=dest.stat().st_size,sha256=hashlib.sha256(dest.read_bytes()).hexdigest()))
        print('DOWNLOADED',name,dest.stat().st_size,flush=True)
    (OUT/'download_manifest.json').write_text(json.dumps(dict(project=URL,scope='Public author-selected examples, not all 44 FILM-R scans; not an independent random test.',files=records),indent=2),encoding='utf8')
if __name__=='__main__':main()
