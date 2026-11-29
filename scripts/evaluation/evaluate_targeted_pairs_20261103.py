"""Matched full-photo repair evaluation plus targeted development diagnostics."""
from pathlib import Path
import sys,re,argparse
ROOT=Path(__file__).resolve().parents[2];sys.path[:0]=[str(ROOT),str(ROOT/'src')]
from scripts.training.train_targeted_pairs_20261103 import OUT,OLD,DATA,read,write,sha
from scripts.evaluation import evaluate_single_multiscale_20261103 as engine
from scripts.evaluation import evaluate_expanded_normals_20261103 as report_engine
from photo_revival.native_zoo_detection import _load
from photo_revival import detector_zoo_models as models
from photo_revival.current_restoration import CONFIG,HEAD
import numpy as np,torch,cv2
from PIL import Image

def targeted(p):
    records=[]
    for name,folder in [('before',OLD),('after',OUT)]:
        model,_=_load(str(folder/'trained/detector.json'),'cuda')
        check_samples=p['targeted_development']+[r for r in p['targeted_train_samples'] if r['kind']=='normal_control']
        for r in check_samples:
            x=np.array(Image.open(DATA/r['image']).convert('RGB'));y=np.array(Image.open(DATA/r['labels']))
            with torch.inference_mode():s=model(models.tensor(x,'cuda')).sigmoid()[0,0].cpu().numpy()
            for t in [.1,.5]:
                selected=s>=t
                records.append(dict(model=name,id=r['id'],split=r['split'],kind=r['kind'],threshold=t,normal=int((y==0).sum()),fp=int(((y==0)&selected).sum()),positive=int((y==1).sum()),tp=int(((y==1)&selected).sum())))
    write(OUT/'targeted_development.json',records)

def report(p):
    report_engine.OUT=OUT;report_engine.OLD=OLD;report_engine.report(p)
    intro='<p>本轮加入8张来源照片的18个审核区域：18个正常对照及144个配对划痕版本。2张来源照片的4个区域保留作定向开发检查。周围未审核像素为255，不参与损失。普通样本池排除了开发来源63。</p><p>原97张真实训练照片、1800步预算、原始初始化、损失与阈值保持一致。定向样本约占正常/合成重放的一半；不是在上轮模型上额外续训。完整69张历史与标注验证照片未用于定向训练。</p>'
    for filename in ['index.html','validation.html']:
        f=OUT/filename;text=f.read_text(encoding='utf-8')
        text=re.sub(r'<p>正常照片由5张扩至.*?</p><p>与上一轮.*?</p>',intro,text,count=1,flags=re.S)
        text=text.replace('扩大正常样本后的36张整图对照','定向配对训练：36张整图对照').replace('扩大训练数据：检测与实际修复对照','定向配对训练：检测与实际修复').replace('扩大数据：固定验证集','定向配对：固定验证集')
        text=text.replace('扩充前','加入定向样本前').replace('扩充后','加入定向样本后')
        f.write_text(text,encoding='utf-8')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['all','report']);stage=ap.parse_args().stage
    torch.set_num_threads(4);cv2.setNumThreads(1);torch.use_deterministic_algorithms(True)
    p=read(OUT/'protocol.json')
    frozen=dict(runner_sha256=sha(__file__),engine_sha256=sha(engine.__file__),report_engine_sha256=sha(report_engine.__file__),protocol_sha256=sha(OUT/'protocol.json'),config_sha256=sha(OUT/'trained/detector.json'),before_config_sha256=sha(OLD/'trained/detector.json'),baseline_config_sha256=sha(CONFIG),A_sha256=sha(HEAD))
    assert frozen['baseline_config_sha256']==p['initial_config_sha256'];assert frozen['A_sha256']==p['repair_sha256']
    if (OUT/'evaluation_protocol.json').exists():assert read(OUT/'evaluation_protocol.json')==frozen
    else:write(OUT/'evaluation_protocol.json',frozen)
    engine.OUT=OUT
    if stage=='all':engine.historical(p);engine.validation(p);engine.normal_checks(p);targeted(p)
    report(p)
