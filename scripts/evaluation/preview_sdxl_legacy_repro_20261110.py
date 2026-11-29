"""Full-photo review panels for the same13 previously reviewed regression cases."""
from PIL import Image, ImageDraw, ImageFont
from evaluate_sdxl_legacy_repro_20261110 import OUT, PREVIOUS, read, picture

def main():
    selected=['D070','D071','D021','D038','N134','N081','P039','D005','D033','D072','D073','D074','D075']
    rows={r['id']:r for r in read(OUT/'real_cases.json')}
    dest=OUT/'review_panels'
    dest.mkdir(exist_ok=True)
    font=ImageFont.truetype('C:/Windows/Fonts/msyh.ttc',19)
    for name in selected:
        panels=[('原图',rows[name]['input']),('上一轮 rank 8 · 512 分块',PREVIOUS/'real'/name/'lora.png'),
                ('同一 rank 8 · 旧推理',OUT/'real'/name/'42/r8_old_inference.png'),
                ('恢复旧训练 · rank 4',OUT/'real'/name/'42/r4_reproduced.png')]
        sheet=Image.new('RGB',(1880,715),'#f7f6f1');draw=ImageDraw.Draw(sheet)
        for i,(label,path) in enumerate(panels):
            draw.text((470*i+10,10),label,font=font,fill='#25332e')
            im=picture(path);scale=min(450/im.width,635/im.height)
            im=im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.LANCZOS)
            sheet.paste(im,(470*i+(470-im.width)//2,55+(635-im.height)//2))
        sheet.save(dest/f'{name}.jpg',quality=96)
    print('Created13 complete-photo review panels; no crops',flush=True)

if __name__=='__main__':
    main()
