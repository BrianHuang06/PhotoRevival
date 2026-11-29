"""Verify mirror bytes against pinned official metadata before using a mirror."""
import json
from pathlib import Path
import time
import requests

DEST = Path("D:/PhotoRevivalData/models/sdxl-inpainting-0.1")
source = json.loads((DEST / "restoration_source.json").read_text())
url = "https://modelscope.cn/api/v1/models/AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1/repo/files?Revision=master&Recursive=true"
response = requests.get(url, timeout=25)
response.raise_for_status()
files = {f['Path']: f for f in response.json()['Data']['Files']}
weights = [f for f in source['files'] if f['path'].endswith('.safetensors')]
for entry in weights:
    mirror = files[entry['path']]
    assert entry['lfs']['oid'] == mirror['Sha256'] and entry['size'] == mirror['Size']
print('All four mirror weight hashes equal pinned official HF hashes', flush=True)
revision = files[weights[0]['path']]['Revision']
path = 'unet/diffusion_pytorch_model.fp16.safetensors'
for use_proxy in (True, False):
    session = requests.Session()
    session.trust_env = use_proxy
    start = time.monotonic()
    try:
        with session.get(f'https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-1.0-inpainting-0.1/resolve/{revision}/{path}',
                         headers={'Range': 'bytes=0-4194303'}, stream=True, timeout=(10, 15)) as result:
            result.raise_for_status()
            count = 0
            for chunk in result.iter_content(1024**2):
                count += len(chunk)
                if count >= 4194304:
                    break
            print(json.dumps({'proxy': use_proxy, 'status': result.status_code, 'seconds': time.monotonic()-start,
                              'bytes_read': count, 'range': result.headers.get('Content-Range')}), flush=True)
    except requests.RequestException as error:
        print(json.dumps({'proxy': use_proxy, 'error': type(error).__name__}), flush=True)
print('Mirror revision '+revision, flush=True)
