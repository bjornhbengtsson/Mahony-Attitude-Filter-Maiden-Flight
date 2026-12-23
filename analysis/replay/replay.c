/* Replays logged gyro/accel through the filter exactly as flown (SDR mod f3f4bef).
   stdin: t state ax ay az gx gy gz ; argv: q0 w x y z ; argv5 = force accel on */
#include <stdio.h>
#include <stdlib.h>
#include "mahony.h"
int main(int c,char**v){MAHONY_FILTER f;QUAT q={atof(v[1]),atof(v[2]),atof(v[3]),atof(v[4])};int force=c>5;
if(mahony_init(&f,q,1.0f,0.0f)!=MAHONY_OK)return 1;
double t,p=-1;int s;float a,b,d,x,y,z;
while(scanf("%lf %d %f %f %f %f %f %f",&t,&s,&a,&b,&d,&x,&y,&z)==8){
 if(p>=0){VECTOR_3F g={deg_to_rad(x),deg_to_rad(y),deg_to_rad(z)},ac={a,b,d};
  mahony_update_imu(&f,g,ac,(float)(t-p),force||s<=3);}
 p=t;printf("%.7f %.7f %.7f %.7f\n",f.attitude.w,f.attitude.x,f.attitude.y,f.attitude.z);}
return 0;}
