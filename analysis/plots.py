import sys;sys.path.insert(0,'.')
from evidence import *
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
S,T1,T2,BL,OR='#191919','#efefef','#9c9c9c','#338ced','#e76624'
plt.rcParams.update({'font.size':13,'axes.facecolor':S,'figure.facecolor':S,'text.color':T1,'axes.labelcolor':T2,'xtick.color':T2,'ytick.color':T2,'axes.edgecolor':'#3a3a3a'})
f,ax=plt.subplots(3,1,figsize=(9,14.5));L=.655;t=d.t.values-L
def deco(a,title,sub,yl):
    a.set_title(title,loc='left',fontsize=17,fontweight='bold',pad=30);a.text(0,1.03,sub,transform=a.transAxes,color=T2,fontsize=12.5)
    a.set_ylabel(yl);a.grid(axis='y',color='#2c2c2c',lw=1);a.set_axisbelow(True)
    for s in('top','right','left'):a.spines[s].set_visible(False)
    a.tick_params(length=0);a.set_xlim(0,20.6)
c=np.load('camroll.npy');ok=(c[:,2]>12)&np.isfinite(c[:,1]);cs=pd.Series(c[ok,1]).rolling(5,center=True,min_periods=1).median().values;ct=c[ok,0]-1/60-3.35-L;u=(ct>.3)&(ct<16.4)
a=ax[0];a.scatter(ct[u][::4],cs[u][::4],s=34,color=OR,edgecolor=S,lw=1.2,zorder=3,label='Measured from the onboard video');a.plot(t,d.gx,color=BL,lw=2,label='Gyro in the flight log')
a.set_ylim(-480,60);deco(a,'The camera confirms the gyro','Roll rate. From 3.8 to 16.3 s: correlation 0.999, RMS difference 3.3°/s','°/s');a.legend(frameon=False,loc='lower right',labelcolor=T1);a.set_xlim(0,17.2)
h=np.cumsum(np.r_[0,-(d.vz.values[1:]+d.vz.values[:-1])/2*np.diff(d.t.values)]);b=d.alt-d.alt[:16].median();a=ax[1];a.set_ylim(0,2400)
a.plot(t,b,color=BL,lw=2);a.plot(t,h,color=OR,lw=2);deco(a,'Dead reckoning lands within 5% at apogee','Height above the pad. Inertial uses the filter attitude, no correction in flight','m')
a.text(12.2,2130,'Barometer, peak 2,115 m',ha='right');a.text(11.2,1560,'Inertial, peak 2,018 m');a.annotate('600 m gap at burnout: likely airflow\nover the pressure port',(2.95,1069),(4.6,520),color=T2,fontsize=12,arrowprops=dict(arrowstyle='-',color=T2,lw=1))
a=ax[2];on=replay(True);tl=lambda q:np.degrees(np.arccos(np.clip(-nose(q)[:,2],-1,1)));sep=lambda q:np.degrees(np.arccos(np.clip((nose(Q)*nose(q)).sum(1),-1,1)))
a.plot(t,sep(on),color=OR,lw=2);a.plot(t,sep(expm(1)),color=BL,lw=2);a.set_ylim(0,28);deco(a,'Why the accelerometer is switched off in flight','Nose direction, difference from the logged flight attitude. PC replay of the log','degrees')
a.text(10.5,24.2,'Accelerometer left on: up to %.0f° off'%sep(on)[(t>0)&(t<20.6)].max());a.text(12.2,5.0,'Off, as flown: within %.1f°'%sep(expm(1))[(t>0)&(t<20.6)].max());a.set_xlabel('Seconds after liftoff')
f.tight_layout(h_pad=2.5);f.savefig('../media/evidence.png',dpi=120)
print(b.max(),h[:470].max())
