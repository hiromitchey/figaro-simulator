"""写真2枚（正面・横顔）の目印から、カメラの位置と頭の目印の立体座標を同時に解き、cams.json へ書く。
別の猫では P の画素位置（写真を縦横 2576x1449 相当に縮めたときの座標）を打ち直す。
使い方：python fitcam.py  → 残差（画素）とカメラ位置を表示。どの目印も残差10画素以内が目安。
鼻先の前後（noseTip の 30）は写真2枚では決まらない（22〜32 で残差がほぼ同じ）。真横の見え方から決めて固定する。
"""
import numpy as np, json
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R
# name: (prior 3D mm (x,f,z), prior sigma, front px (crop+500), profile px(display*1.288))
P={ # x>0 = 猫の左 = 正面写真では向かって右
'irisL':((23.2,-6,0),(.4,1.5,.01),(517,542),None),'irisR':((-23.2,-6,0),(.4,1.5,.01),(245,482),(1003,514)),
'apexR':((-23.8,0,0),(1,.5,1),None,(1056,508)),
'inL':((12,-3,-5),(3,4,3),(450,561),None),'inR':((-12,-3,-5),(3,4,3),(290,552),(1098,548)),
'outL':((33,-10,1),(3,4,3),(573,545),None),'outR':((-33,-10,1),(3,4,3),(187,468),(960,497)),
'noseTL':((8,24,-22),(2,6,8),(390,681),None),'noseTR':((-8,24,-22),(2,6,8),(285,660),(1207,672)),
'noseTip':((0,30,-20),(.3,.02,8),(341,668),(1262,622)),
'noseB':((0,25,-30),(.3,8,8),(326,726),(1233,692)),
'mouth':((0,22,-37),(.3,8,8),(322,757),None),
'chin':((0,14,-46),(.3,8,8),(335,806),(1165,835)),
'tipL':((55,-45,62),(8,12,12),(765,212),None),'tipR':((-55,-45,62),(8,12,12),(125,75),None),
'earInL':((24,-38,42),(6,14,10),(560,290),None),'earInR':((-24,-38,42),(6,14,10),(300,255),None),
'earOutL':((50,-60,14),(6,16,10),(700,475),None),'earOutR':((-50,-60,14),(6,16,10),(140,365),(440,432)),
'crown':((0,-15,45),(.3,14,14),(440,262),(1040,95))}
N=list(P); X0=np.array([P[n][0] for n in N],float); S=np.array([P[n][1] for n in N],float)
F=[np.array(P[n][2],float)+(500,0) if P[n][2] else None for n in N]; Q=[np.array(P[n][3],float)*1.288 if P[n][3] else None for n in N]
C=np.array([1288,724.5])
A=np.array([[1,0,0],[0,0,-1],[0,-1,0]],float); B=np.array([[0,1,0],[0,0,-1],[1,0,0]],float)
def mat(c,base): return R.from_rotvec(c[:3]).as_matrix()@base
def proj(X,c,base):  # c: rotvec(3), t(3), logf ; カメラ座標 右・下・奥
    r=mat(c,base); Y=X@r.T+c[3:6]; f=np.exp(c[6]); return C+f*Y[:,:2]/Y[:,2:3]
# 正面カメラ：右=+x(猫の左), 下=-z, 奥=-f
r1=np.array([0,0,np.radians(12)])
# 横カメラ：猫の右側から。右=+f, 下=-z, 奥=+x
r2=np.zeros(3)+.001
c1=np.r_[r1,0,0,350,np.log(2400)]; c2=np.r_[r2,0,0,250,np.log(2400)]
c1[3:5]=(np.array([881,512])-C)/2400*350; c2[3:5]=(np.array([1056,515])*1.288-C)/2400*250-np.array([0,0])
def res(v):
    X=v[14:].reshape(-1,3); a=proj(X,v[:7],A); b=proj(X,v[7:14],B); e=[]
    for i,n in enumerate(N):
        if F[i] is not None: e+=list((a[i]-F[i])/3)
        if Q[i] is not None: e+=list((b[i]-Q[i])/(6 if 'ear' in n else 3))
        e+=list((X[i]-X0[i])/S[i]*.5)
    # 左右対称
    for n in N:
        if n.endswith('L') and n[:-1]+'R' in N:
            l,r=X[N.index(n)],X[N.index(n[:-1]+'R')]; w=.4 if 'ear' in n or 'tip' in n else 1
            e+=list((l*[1,1,1]+r*[1,-1,-1])*w/ .6)
    e+=[(v[6]-np.log(2200))/.25,(v[13]-np.log(2600))/.35]
    return np.array(e)
s=least_squares(res,np.r_[c1,c2,X0.ravel()],x_scale='jac',max_nfev=600)
v=s.x; X=v[14:].reshape(-1,3); a=proj(X,v[:7],A); b=proj(X,v[7:14],B); print('cost',s.cost)
for i,n in enumerate(N): print(f'{n:8}',X[i].round(1), 'F',None if F[i] is None else (a[i]-F[i]).round(1),'P',None if Q[i] is None else (b[i]-Q[i]).round(1))
for c,ba in ((v[:7],A),(v[7:14],B)):
    M=mat(c,ba); pos=-M.T@c[3:6]; print('camera at',pos.round(0),'f',np.exp(c[6]).round(0),'elev',np.degrees(np.arctan2(pos[2],np.hypot(pos[0],pos[1]))).round(1),'az',np.degrees(np.arctan2(pos[0],pos[1])).round(1))
json.dump({'front':v[:7].tolist(),'side':v[7:14].tolist(),'pts':{n:X[i].tolist() for i,n in enumerate(N)}},open('cams.json','w'))
# 横顔の輪郭を正中面(x=0)へ逆投影
def back(px,c,x=0):
    M=mat(c,B); pos=-M.T@c[3:6]; d=M.T@np.r_[(np.array(px)*1.288-C)/np.exp(c[6]),1]; k=(x-pos[0])/d[0]; return pos+k*d
for p in [(880,-10),(960,30),(1030,90),(1100,130),(1130,180),(1165,220),(1180,290),(1172,390),(1177,450),(1195,520),(1230,570),(1258,605),(1264,632),(1250,672),(1233,692),(1233,722),(1215,760),(1190,800),(1150,843),(1100,868)]: print(p,back(p,v[7:14])[1:].round(1))
