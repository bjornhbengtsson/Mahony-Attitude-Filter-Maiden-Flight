# Mahony Attitude Filter Maiden Flight

[![Film loop: the flight computer, a sensor powering on, the rocket closing up, then the real liftoff](media/hero.webp)](https://youtu.be/AqYHhS2tfgw)

*Click the loop to watch the [full film on YouTube](https://youtu.be/AqYHhS2tfgw) (71 s, with a soundtrack over the real launch audio). The launch footage and the numbers on screen are real.*

Here's an exciting video I put together showcasing our flight computer and a successful rocket flight. 
Last summer I wrote a Mahony attitude filter in embedded C to improve our attitude determination for eventual controlled flight. This semester the code ran on its maiden flight, with great success - through 15 g acceleration and up to almost 10k ft apogee above sea level - computing quaternions onboard, translating reference frames, and propagating attitude quaternions using gyro sensor data for near-perfect attitude determination. 
Thank God.


| 2,115 m | 277 m/s | 15.0 g | 2,619° | 0.999 |
|:---:|:---:|:---:|:---:|:---:|
| apogee above pad | peak speed | peak acceleration | roll tracked, liftoff to near apogee | correlation, gyro to video |

![Height and speed through the flight, from liftoff to deployment](media/flight.png)

## The Hardware

![Sun Devil Rocketry flight computer, Rev 2, seen from above with every part in place](media/stills/board_rev2.jpg)

*Flight computer Rev 2, rendered from the board's CAD model.*

The Sun Devil Rocketry flight computer, Rev 2: an STM32H750 and four sensors. The filter needs only the IMU. The magnetometer and barometer gave independent data to check it against.

| <img src="media/stills/sensor_imu.jpg" width="175" alt="BMI270 on the board"> | <img src="media/stills/sensor_mag.jpg" width="175" alt="BMM150 on the board"> | <img src="media/stills/sensor_baro.jpg" width="175" alt="BMP390 on the board"> | <img src="media/stills/sensor_gps.jpg" width="175" alt="u-blox MAX-8C on the board"> |
|:---:|:---:|:---:|:---:|
| **BMI270**<br>IMU | **BMM150**<br>Magnetometer | **BMP390**<br>Barometer | **MAX-8C**<br>GPS |
| **Records**<br>Angular velocity ±2000°/s,<br>acceleration ±16 g | **Records**<br>Field to ±1300 µT (x, y)<br>and ±2500 µT (z) | **Records**<br>Air pressure,<br>300 to 1250 hPa | **Records**<br>Latitude and longitude,<br>ground speed |
| **Precision**<br>Steps of 0.061°/s<br>and 0.0048 m/s² | **Precision**<br>0.3 µT resolution<br>Logged uncalibrated | **Precision**<br>±0.03 hPa relative,<br>about ±0.25 m height | **Precision**<br>2.5 m position<br>(CEP, half of all fixes) |
| **Inputs to the filter**<br>Gyro all flight,<br>accelerometer on pad | **Checked the roll**<br>Compared with the gyro,<br>not a filter input | **Checked the height**<br>Also fed the flown<br>apogee detector | **Logged only**<br>Not a filter input,<br>dropped out in flight |

<sub>Ranges and accuracy are the manufacturers' figures. The IMU steps are the smallest changes in the flight log.</sub>

## How the filter works

The filter stores attitude as a quaternion, $q$. This is four numbers that describe a rotation from the rocket's body frame to the world frame. Each update has four steps.

```mermaid
flowchart TD
    G["Gyro<br/>angular velocity"] --> SUM["3. Correct<br/>add Kp × error"]
    A["Accelerometer"] --> GATE{"On the pad, and<br/>0.85 g to 1.15 g?"}
    GATE -- "yes" --> CMP["2. Compare<br/>measured up<br/>× predicted up"]
    GATE -- "no: gyro only" --> SUM
    Q[("Attitude q")] --> PRED["1. Predict<br/>where is up?"]
    PRED --> CMP
    CMP -- "error" --> SUM
    SUM --> INT["4. Integrate,<br/>normalise"]
    INT --> Q
```

The excerpts below are copied from [`firmware_as_flown/mahony.c`](firmware_as_flown/mahony.c).

### 1. Predict

If the current attitude is right, where should "up" appear to the sensor?

```math
\hat{\mathbf{g}}_b = q^{*} \otimes \hat{\mathbf{g}}_w \otimes q, \qquad \hat{\mathbf{g}}_w = (0,\ 0,\ -1)
```

```c
    gravity_world.w = 0.0f;
    gravity_world.x = 0.0f;
    gravity_world.y = 0.0f;
    gravity_world.z = -1.0f;

    gravity_body_quat = quat_rotate_world_to_body(filter->attitude, gravity_world);
```

[mahony.c, lines 260 to 265](firmware_as_flown/mahony.c#L260-L265)

This turns a fixed world direction into the rocket's own frame. The code calls it gravity. The world z axis points down, so −1 means up, which is what an accelerometer reads when it is standing still.

### 2. Compare

How far is the prediction from what the accelerometer measured?

```math
\mathbf{e} = \hat{\mathbf{a}} \times \hat{\mathbf{g}}_b
```

```c
    /*
    * measured x estimated produces a correction that drives the
    * estimated gravity direction toward the measured direction.
    */
    attitude_error = vector_cross(accel_body, gravity_estimated_body);
```

[mahony.c, lines 271 to 275](firmware_as_flown/mahony.c#L271-L275)

The cross product is zero when the two directions line up. When they do not, it points along the axis to turn about, and it grows with the size of the error.

### 3. Correct

Nudge the measured angular velocity so the error shrinks.

```math
\boldsymbol{\omega}' = \boldsymbol{\omega} + K_p\,\mathbf{e} + K_i\!\int\!\mathbf{e}\,dt
```

```c
    proportional_correction = vector_scale(attitude_error, filter->proportional_gain);

    gyro_corrected = vector_add(gyro_corrected, proportional_correction);
    gyro_corrected = vector_add(gyro_corrected, filter->integral_error);
```

[mahony.c, lines 295 to 298](firmware_as_flown/mahony.c#L295-L298)

This flight used `Kp = 1.0` and `Ki = 0`. The integral term is in the code, but it was not active. Steps 1 to 3 run only when the accelerometer is allowed. In flight they are skipped, and the raw gyro angular velocity goes straight to step 4.

### 4. Integrate and normalise

Turn the attitude by the corrected angular velocity, then clean up the result.

```math
\dot{q} = \tfrac{1}{2}\,q \otimes \boldsymbol{\omega}', \qquad q \leftarrow \frac{q + \dot{q}\,\Delta t}{\lVert q + \dot{q}\,\Delta t \rVert}
```

```c
/* q_dot = 0.5 * q * omega_body */
attitude_derivative = quat_mult(filter->attitude, angular_velocity);
attitude_derivative = quat_scale(attitude_derivative, 0.5f);

/* Scale q_dot by delta_t, add to attitude, and normalize*/
attitude_delta = quat_scale(attitude_derivative, delta_time_s);
filter->attitude = quat_add(filter->attitude, attitude_delta);
filter->attitude = quat_normalize(filter->attitude);
```

[mahony.c, lines 166 to 173](firmware_as_flown/mahony.c#L166-L173)

A quaternion is a valid rotation only when its length is 1. Each small step stretches it a little, so the last line scales it back.

## Results

![Roll rate from the gyro, with the roll rate measured from the onboard video on top of it](media/roll_video.png)

**The camera proves the roll rate.** Rotation measured from the ground in the onboard footage matches the gyro rate fed to the filter, and the logged quaternion turns at that same rate, so the filter calculated roll correctly. Total roll differs by **1.2%**: 1,613° by camera, 1,593° by gyro.

<br>

![Height above the pad from the barometer and from inertial data on the filter's attitude](media/height.png)

**Inertial height is comparable to barometric height, and it can find apogee.** It peaks 4.6% lower, but only 0.45 s after the barometer peak, within **2.5%** of the time to apogee and 2.18 s before deployment. The barometric detector in the flight code never fired.

<br>

![Nose direction error with the accelerometer left on and switched off](media/accel_off.png)

**The accelerometer gives false readings in flight.** It feels thrust and drag, not gravity, so it is not useful for sensor fusion there. [One line of firmware](https://github.com/SunDevilRocketry/mod/blob/f3f4bef522489b06893c1f183704b4cbdb288142/sensor/sensor.c#L525) switches it off at launch. Left on, it throws the nose direction up to 23° off.

<sub>The blue line is a finer integration of the logged gyro. The flight code itself, replayed at the slower log rate, drifts up to 10.0° by deployment.</sub>

<br>

![Total roll from the gyro, with total roll from the magnetometer on top of it](media/mag_roll.png)

**The magnetometer roll agrees with the gyroscope roll.** They end 4° apart after more than seven turns: 2,615° and 2,619°. That makes it a strong candidate for sensor fusion in the Mahony filter, once it is calibrated.

<sub>Magnetometer values are raw. Each axis was scaled to its own swing, and the starting angle and direction were matched to the gyro. The video clock was aligned using the roll signal, then confirmed at separation.</sub>

<br>

![Nose tilt from the flight filter and from the onboard video, with the nose-direction error below](media/pitch_yaw.png)

![Horizon predicted by the filter in yellow and the detected horizon edge in red, on three onboard video frames](media/horizon_overlay.png)

Nose tilt matched the onboard video's horizon within about 2° RMS near apogee.

## Errors and corrections

### Barometer in boost

It read about 600 m high at burnout, probably from airflow over the pressure port. The fused filter below trusts it less at speed.

### Missed apogee

The state stayed at `COAST` for the whole descent. This was false, and the deployment had to be triggered by an external flight device, like an EasyMini altimeter.

- **How it should work:** [the detector](https://github.com/SunDevilRocketry/Flight-Computer-Firmware/blob/v2.7.0/app/rev2/state_transition.c#L136-L168) waits for a set number of altitude samples in a row, each lower than the last. Any sample that is not lower resets the count to zero.
- **Likely cause:** the loop ran faster than the barometer updated. A repeated reading counts as "not lower", so the count kept resetting. The log supports this: it holds 16 falling samples in a row, and the detector still never fired. The other explanation is that the required count was set above 16. The setting and the loop rate still need to be confirmed.
- **Fix:** detect apogee from fused vertical velocity instead of falling altitude samples.

## Apogee from fused velocity

An [MEKF](mekf/mekf.c) adds gyro bias estimation, and a small Kalman filter fuses vertical acceleration with the barometer. Apogee is the moment vertical velocity drops below zero.

![Height from the barometer, inertial data and fusion, and the fused vertical velocity crossing zero near apogee](media/apogee.png)

Replayed on this flight's log, it declares apogee at **18.43 s**, 0.37 s after the barometer peak and 2.27 s before deployment. It held up across 972 combinations of noise, bias and tuning, every one before deployment.

<sub>A replay of one flight on a PC, not yet flown. The barometer error model was sized on this same log.</sub>

## Conclusion

The filter worked on its first flight. It levelled on the pad, ran on the gyro alone through 15.0 g and more than seven turns, and its roll matched two sensors it never used. Its attitude was good enough to turn raw acceleration into an apogee height within 5% of the barometer, and to time an apogee that the flight computer missed.

**What it opens up:**

- **Safer deployment.** Fused velocity can run on the flight computer to detect apogee, with a barometer check and a timer as backups.
- **Better attitude.** A calibrated magnetometer can correct the gyro in flight, when the accelerometer cannot.
- **Active control.** Roll control and airbrakes both need a live attitude estimate like this one.

## Run it

Python 3.10 or newer, `gcc` and bash. [CI](.github/workflows/analysis.yml) runs the same steps on every push.

```bash
pip install -r requirements.txt
cd analysis && gcc -O2 -I../firmware_as_flown -Ireplay ../firmware_as_flown/mahony.c ../firmware_as_flown/math_sdr.c replay/replay.c -lm -o replay/replay && gcc -O2 -I../firmware_as_flown -I../mekf -Ireplay ../mekf/mekf.c ../firmware_as_flown/math_sdr.c replay/mekf_replay.c -lm -o replay/mekf_replay
python evidence.py && python mag_roll.py && python apogee_mekf.py && python plots.py
```

| Folder | |
|---|---|
| [`firmware_as_flown/`](firmware_as_flown) | The flight filter, unmodified |
| [`mekf/`](mekf) | The MEKF for the next version |
| [`analysis/`](analysis) | Evidence scripts and C replays |
| [`data/`](data) | Flight log: 4,598 rows, 188 s |
| [`hud/`](hud), [`labels/`](labels), [`blender/`](blender) | The code that made the film |

## Credits

- **Bjorn Bengtsson:** gyro propagation, proportional correction, accelerometer gating, integral term and anti-windup, status codes and tests. Also the MEKF, and the analysis and film in this repo.
- **Nicholas Armistead:** gravity-vector sign change, shared vector math, disabling the yaw integral, and firmware integration.
- **Sun Devil Rocketry avionics team:** the board, drivers and state machine.
- **Joseph Vu:** the rocket. **Joseph Quam:** the avionics bay.

A portable version with unit tests is in [guidance-navigation-control](https://github.com/bjornhbengtsson/guidance-navigation-control). It uses the opposite sign for the world reference.

Code is under the [BSD-3-Clause licence](LICENSE). The flight firmware is copyright Sun Devil Rocketry. See [NOTICE](NOTICE) for the rest.
