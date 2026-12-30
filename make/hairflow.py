"""写真から毛の流れを読む。左に写真、右に毛の向きの線を重ねた絵を書く。
使い方：python hairflow.py 写真.jpg 出力.jpg 左 上 右 下（切り抜き範囲を 0〜1 で）
"""
from PIL import Image,ImageOps,ImageEnhance,ImageDraw
import numpy as np
from scipy import ndimage as ni
import sys
src,out,x0,y0,x1,y1=sys.argv[1:3]+[float(v) for v in sys.argv[3:7]]   # 切り抜く範囲は 0〜1
c=ImageOps.exif_transpose(Image.open(src)).convert('RGB'); w,h=c.size
c=c.crop((int(w*x0),int(h*y0),int(w*x1),int(h*y1))); c=c.resize((1000,int(1000*c.height/c.width))); H=c.height
g=np.asarray(c.convert('L'),float)
c=ImageEnhance.Contrast(ImageEnhance.Brightness(c).enhance(1.7)).enhance(1.25)
gx=ni.gaussian_filter(g,2.5,order=(0,1)); gy=ni.gaussian_filter(g,2.5,order=(1,0))
J=[ni.gaussian_filter(t,26) for t in (gx*gx,gy*gy,gx*gy)]
th=.5*np.arctan2(2*J[2],J[0]-J[1])+np.pi/2; coh=np.hypot(J[0]-J[1],2*J[2])/(J[0]+J[1]+1e-9)
o=Image.new('RGB',(2000,H)); o.paste(c,(0,0)); e=c.copy(); d=ImageDraw.Draw(e)
for y in range(40,H,55):
    for x in range(40,1000,55):
        if coh[y,x]>.25:
            dx,dy=np.cos(th[y,x])*22,np.sin(th[y,x])*22; d.line((x-dx,y-dy,x+dx,y+dy),fill=(255,60,40),width=4)
o.paste(e,(1000,0)); o.save(out)
