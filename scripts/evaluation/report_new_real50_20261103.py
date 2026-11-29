from pathlib import Path
import sys,json,collections
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
import numpy as np
from PIL import Image,ImageOps,ImageDraw,ImageFont
from scripts.evaluation.pilot_global_enhancement import mild,digest
OUT=ROOT/'artifacts/evaluations/new_real50_own_A_20261103'

def main():
    protocol=json.loads((OUT/'protocol.json').read_text(encoding='utf-8'))
    items=protocol['items'];records=json.loads((OUT/'results.json').read_text(encoding='utf-8'))
    assert len(items)==len(records)==50
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',21)
    cards=[];stats=[]
    for item,record in zip(items,records):
        rid=item['review_id'];assert record['id']==rid
        folder=OUT/rid;source=ROOT/'MarkedImages'/item['export_path']
        assert digest(source)==item['export_sha256']
        for name,hsh in record['hashes'].items():assert digest(folder/name)==hsh
        original=Image.open(source).convert('RGB');a=Image.open(folder/'own_A.png').convert('RGB')
        assert original.size==a.size
        mask=np.array(Image.open(folder/'mask.png'))
        assert set(np.unique(mask)).issubset({0,255})
        assert np.array_equal(np.array(a)[mask==0],np.array(original)[mask==0])
        original.thumbnail((1024,1024),Image.Resampling.LANCZOS);a=a.resize(original.size,Image.Resampling.LANCZOS)
        enhanced,params=mild(np.array(a));enhanced=Image.fromarray(enhanced);enhanced.save(folder/'mild.png')
        w,h=500,min(700,round(original.height*500/original.width))
        board=Image.new('RGB',(1540,h+60),'#f7f5ef');d=ImageDraw.Draw(board)
        for j,(im,label) in enumerate(zip([original,a,enhanced],['原图','本次新运行 A 修复','A + 温和增强'])):
            thumb=ImageOps.contain(im,(w,h),Image.Resampling.LANCZOS);x=10+j*510
            d.text((x,10),label,font=font,fill='#243b30');board.paste(thumb,(x+(w-thumb.width)//2,50+(h-thumb.height)//2))
        board.save(folder/'enhanced_comparison.jpg',quality=95)
        stats.append(dict(id=rid,mask_coverage=record['coverage'],mild_parameters=params,source_hash_verified=True,output_hashes_verified=True,outside_auto_mask_unchanged=True))
        cards.append(f'<article id="{rid}"><h2>{rid} · {item["provider"]}</h2><a href="{rid}/enhanced_comparison.jpg"><img loading="lazy" src="{rid}/enhanced_comparison.jpg"></a><p><a href="{rid}/comparison.jpg">查看自动检测和Telea对照</a> · <a href="{rid}/own_A.png">原尺寸A结果</a> · <a href="{rid}/mild.png">1024尺寸增强结果</a></p></article>')
    page='''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>新增50张 · 自动修复与温和增强</title><style>body{max-width:1600px;margin:auto;padding:24px;background:#f7f5ef;color:#243b30;font:18px/1.7 sans-serif}img{width:100%;height:auto}article{background:white;padding:18px;margin:24px 0}a{color:#16674b}</style><h1>新增50张：自动检测 → 自有A修复 → 温和增强</h1><p>本批重新运行自动检测和A修复，不是复用旧500张。核对586份本地实验记录，并排除相同来源、相同文件和感知近似候选后，查看100张原图，选出50张。没有人工补画选区，没有训练或改变默认模型。</p><p>排除了用户指出的满幅密集划伤老肖像；本批包括褪淡、泛灰、局部瑕疵及相对完好对照，不能称为50张重度破损。图像类型与破损标签仍可能有误。历史记录筛查不能证明从未用于训练，近重复排除也不完美。本批均为非test数据。</p><p>左原图，中本次新运行A修复，右温和增强。完整画面；对比与增强统一最长边1024，A原尺寸结果可下载。增强会改变全图，不适用A修复的选区外不变约束。</p>'''+''.join(cards)+'</html>'
    (OUT/'enhanced.html').write_text(page,encoding='utf-8')
    (OUT/'verification.json').write_text(json.dumps(dict(count=50,source_hashes_verified=True,all_saved_repair_hashes_verified=True,all_A_outside_auto_mask_unchanged=True,new_detector_and_A_inference=True,manual_masks=False,training=False,statistics=stats,browser_tested=False),ensure_ascii=False,indent=2),encoding='utf-8')
    print('Verified50 and generated enhanced gallery',flush=True)

if __name__=='__main__':main()
