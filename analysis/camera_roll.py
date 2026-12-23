import cv2,numpy as np
c=cv2.VideoCapture('../media/onboard_raw.mp4');p=None;out=[]
H,W=720,1280;m=np.zeros((H,W),np.uint8);cv2.circle(m,(640,360),350,255,-1)
cv2.fillPoly(m,[np.array([[640,300],[1200,720],[80,720]])],0);cv2.rectangle(m,(520,250),(760,420),0,-1)
i=0
while 1:
    ok,f=c.read()
    if not ok:break
    g=cv2.cvtColor(f,6);g=cv2.createCLAHE(3).apply(g)
    if p is not None:
        a=cv2.goodFeaturesToTrack(p,600,.005,8,mask=m);r=(i/30,np.nan,0)
        if a is not None:
            b,s,_=cv2.calcOpticalFlowPyrLK(p,g,a,None,winSize=(31,31),maxLevel=5)
            b2,s2,_=cv2.calcOpticalFlowPyrLK(g,p,b,None,winSize=(31,31),maxLevel=5)
            k=(s[:,0]==1)&(np.linalg.norm(a-b2,axis=2)[:,0]<1)
            if k.sum()>15:
                M,inl=cv2.estimateAffinePartial2D(a[k],b[k],ransacReprojThreshold=2)
                if M is not None:r=(i/30,np.degrees(np.arctan2(M[1,0],M[0,0]))*30,int(inl.sum()))
        out.append(r)
    p=g;i+=1
np.save('camroll.npy',np.array(out));o=np.array(out)
for k in range(110,len(o),12):print(o[k].round(1))
