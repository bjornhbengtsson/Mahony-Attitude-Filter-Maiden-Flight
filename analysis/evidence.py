from load import *
import subprocess,os
Q=d[['qw','qx','qy','qz']].values
def replay(force=False,gate=None):
    x=d[['t','st','ax','ay','az','gx','gy','gz']].to_csv(sep=' ',header=False,index=False)
    r=subprocess.run([os.path.abspath('replay/replay'),*map(str,Q[0]),*(['1'] if force else [])],input=x,capture_output=True,text=True).stdout
    return np.array([l.split() for l in r.split('\n') if l],float)
def mul(a,b):
    w,x,y,z=a;p,q,r,s=b;return np.array([w*p-x*q-y*r-z*s,w*q+x*p+y*s-z*r,w*r-x*s+y*p+z*q,w*s+x*r-y*q+z*p])
def expm(trap):
    G=np.radians(d[['gx','gy','gz']].values);t=d.t.values;q=Q[17].copy();o=[*Q[:18]]
    for i in range(18,len(d)):
        w=(G[i]+G[i-1])/2 if trap else G[i];th=w*(t[i]-t[i-1]);a=np.linalg.norm(th)
        dq=np.r_[np.cos(a/2),th*(.5 if a<1e-9 else np.sin(a/2)/a)];q=mul(q,dq);q/=np.linalg.norm(q);o.append(q)
    return np.array(o)
def err(A,B):return np.degrees(2*np.arccos(np.clip(np.abs((A*B).sum(1)),0,1)))
def nose(q):
    w,x,y,z=q.T;return np.stack([w*w+x*x-y*y-z*z,2*(x*y+w*z),2*(x*z-w*y)],1)
if __name__=='__main__':
    R={'as-flown code @log rate':replay(),'exp map, end sample':expm(0),'exp map, trapezoid':expm(1),'accel forced on (gate still on)':replay(True)}
    for k,r in R.items():
        e=err(Q,r);ne=np.degrees(np.arccos(np.clip((nose(Q)*nose(r)).sum(1),-1,1)))
        print(k,'total err @t',[(t,round(e[(d.t-t).abs().idxmin()],1)) for t in(1,2,3.6,5,8,12,18.7,21.3)],'nose err',[(t,round(ne[(d.t-t).abs().idxmin()],2)) for t in(3.6,12,18.7,21.3)])
    # implied per-step rotation in the log vs gyro
    dq=[];
    for i in range(1,len(d)):
        a=Q[i-1]*[1,-1,-1,-1];x=mul(a,Q[i]);x*=np.sign(x[0]) or 1;dq.append(np.degrees(2*np.arctan2(x[1],x[0]))/(d.t[i]-d.t[i-1]))
    dq=np.array(dq);s=slice(60,440);print('roll rate implied by logged q / gyro, slope',np.polyfit((d.gx.values[1:]+d.gx.values[:-1])[s]/2,dq[s],1))
    c=np.load('camroll.npy');ok=(c[:,2]>12)&np.isfinite(c[:,1]);best=[]
    for off in np.arange(2.8,4.2,.005):
        T=c[:,0]-1/60-off;u=ok&(T>.9)&(T<17);g=np.interp(T[u],d.t,d.gx);best.append((np.median(np.abs(g-c[u,1])),off))
    b=min(best);off=b[1];T=c[:,0]-1/60-off;u=ok&(T>4.5)&(T<17);g=np.interp(T[u],d.t,d.gx)
    print('offset video-log',b, 'slope',np.polyfit(g,c[u,1],1),'rms',np.sqrt(np.mean((g-c[u,1])**2)),'corr',np.corrcoef(g,c[u,1])[0,1])
    # total roll T
    print('integrated roll 4.5-17s gyro',np.trapezoid(d.gx[(d.t>4.5)&(d.t<17)],d.t[(d.t>4.5)&(d.t<17)]),'cam',np.trapezoid(c[u,1],T[u]))
    print('distinct baro frac',(d.P.diff()!=0).mean(),'distinct gyro',(d.gx.diff()!=0).mean(),'mag',(d.mx.diff()!=0).mean())
