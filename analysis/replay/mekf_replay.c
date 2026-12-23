/* Replays logged gyro/accel through the MEKF in ../mekf.
   stdin: t state ax ay az gx gy gz ; stdout: up_x up_y up_z = world "up" seen in the body frame, then gyro bias in deg/s
   argv: accel direction std, gyro noise density, gyro offset added to every axis in deg/s (all optional)
   The MEKF world z axis points UP. The flight firmware's points DOWN. So the logged quaternion is not used here:
   the filter starts from the first accelerometer sample. Heading is arbitrary, and height does not need it. */
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include "mekf.h"
int main(int c, char **v)
{
/* Defaults are the values in the MEKF unit tests. */
MEKF_CONFIG k = { {0.10f,0.20f,0.30f}, {0.01f,0.02f,0.03f}, 0.005f, 0.0001f, 0.05f, 9.80665f, 1.50f, 11.344867f, 0.10f };
VECTOR_3F zero = {0.0f,0.0f,0.0f};
MEKF_FILTER f; double t, p = 0; int s, started = 0; float off = 0, a, b, d, x, y, z;
if (c > 1) k.accelerometer_direction_std = atof(v[1]);
if (c > 2) k.gyro_noise_density_rad_s_sqrt_hz = atof(v[2]);
if (c > 3) off = atof(v[3]);
while (scanf("%lf %d %f %f %f %f %f %f", &t, &s, &a, &b, &d, &x, &y, &z) == 8)
    {
    VECTOR_3F acc = {a, b, d}, g = {deg_to_rad(x + off), deg_to_rad(y + off), deg_to_rad(z + off)};
    if (!started)
        {   /* shortest rotation that takes the measured up direction to world +z */
        float n = sqrtf(a*a + b*b + d*d);
        QUAT q = {1.0f + d/n, b/n, -a/n, 0.0f};
        if (!mekf_init(&f, q, zero, &k)) return 1;
        started = 1;
        }
    else if (!mekf_predict(&f, g, (float)(t - p))) return 2;
    if (s <= 3) mekf_update_accelerometer(&f, acc);    /* same rule as the flight: pad only */
    p = t;
    { QUAT up = {0.0f, 0.0f, 0.0f, 1.0f}; up = quat_rotate_world_to_body(f.attitude, up);
    printf("%.7f %.7f %.7f %.5f %.5f %.5f\n", up.x, up.y, up.z, f.gyro_bias_rad_s.x*57.29578f, f.gyro_bias_rad_s.y*57.29578f, f.gyro_bias_rad_s.z*57.29578f); }
    }
return 0;
}
