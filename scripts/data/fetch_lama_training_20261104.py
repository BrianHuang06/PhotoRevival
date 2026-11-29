"""Restore the exact previously reviewed LaMa export to the user's D drive."""
from pathlib import Path
import hashlib, urllib.request, json, time
DEST = Path('D:/PhotoRevivalData/models/lama_training_20261104')
URL = 'https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt'
EXPECTED = '7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c'
def main():
    DEST.mkdir(parents=True, exist_ok=True)
    output = DEST/'big-lama.pt'
    if output.exists():
        assert hashlib.sha256(output.read_bytes()).hexdigest() == EXPECTED
        print('EXISTING VERIFIED', output); return
    partial = DEST/'big-lama.pt.partial'
    n = 0; start = time.monotonic(); digest = hashlib.sha256()
    with urllib.request.urlopen(URL, timeout=60) as response, partial.open('wb') as stream:
        while chunk := response.read(1024*1024):
            n += len(chunk); assert n <= 205803670
            stream.write(chunk); digest.update(chunk)
            if n % (32*1024*1024) == 0: print(n, 'bytes', flush=True)
    assert n == 205803670 and digest.hexdigest() == EXPECTED
    partial.replace(output)
    (DEST/'provenance.json').write_text(json.dumps(dict(url=URL, bytes=n, sha256=EXPECTED,
        architecture_source='https://github.com/advimman/lama',
        distributor='https://github.com/enesmsahin/simple-lama-inpainting',
        note='Third-party TorchScript export. Exact hash matches previously used local release; not an upstream authenticated checksum.',
        seconds=time.monotonic()-start), indent=2), encoding='utf-8')
    print('VERIFIED', output, flush=True)
if __name__ == '__main__': main()
