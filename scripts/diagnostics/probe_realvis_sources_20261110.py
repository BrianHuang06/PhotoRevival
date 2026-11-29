from concurrent.futures import ThreadPoolExecutor
import requests
import time

def probe(url):
    start=time.monotonic()
    try:
        with requests.get(url,timeout=(10,20),stream=True) as r:
            data=next(r.iter_content(65536),b'')
            return dict(url=url,status=r.status_code,seconds=round(time.monotonic()-start,2),sample=data[:150].decode('utf-8',errors='replace') if 'api/' in url else len(data))
    except Exception as e:return dict(url=url,error=type(e).__name__)

def speed(spec):
    host,direct=spec
    session=requests.Session();session.trust_env=not direct
    url=f'https://{host}/OzzyGT/RealVisXL_V4.0_inpainting/resolve/d96a5d31bda33a1295cac59cae975b5ac4875339/unet/diffusion_pytorch_model.fp16.safetensors?probe={time.time_ns()}'
    start=time.monotonic();count=0
    try:
        with session.get(url,headers={'Range':'bytes=0-4194303'},stream=True,timeout=(10,15)) as response:
            for chunk in response.iter_content(65536):
                count+=len(chunk)
                if count>=4194304 or time.monotonic()-start>20:break
            return dict(host=host,direct=direct,status=response.status_code,bytes=count,seconds=round(time.monotonic()-start,2),range=response.headers.get('Content-Range'))
    except Exception as e:return dict(host=host,direct=direct,error=type(e).__name__,bytes=count,seconds=round(time.monotonic()-start,2))

if __name__=='__main__':
    urls=[
      'https://modelscope.cn/api/v1/models/OzzyGT/RealVisXL_V4.0_inpainting/repo/files?Revision=master&Recursive=true',
      'https://modelscope.cn/api/v1/models/AI-ModelScope/RealVisXL_V4.0_inpainting/repo/files?Revision=master&Recursive=true',
      'https://hf-mirror.com/OzzyGT/RealVisXL_V4.0_inpainting/resolve/d96a5d31bda33a1295cac59cae975b5ac4875339/unet/diffusion_pytorch_model.fp16.safetensors',
      'https://huggingface.co/OzzyGT/RealVisXL_V4.0_inpainting/resolve/d96a5d31bda33a1295cac59cae975b5ac4875339/unet/diffusion_pytorch_model.fp16.safetensors?download=true'
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for result in pool.map(speed,[(host,direct) for host in ('huggingface.co','hf-mirror.com') for direct in (False,True)]):print(result,flush=True)
