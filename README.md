# Mahony Attitude Filter Maiden Flight

[![Film loop: the flight computer, a sensor powering on, the rocket closing up, then the real liftoff](media/hero.webp)](https://youtu.be/Ic4csHnUf3A)

*Click the loop to watch the [full film on YouTube](https://youtu.be/Ic4csHnUf3A) (71 s, with launch audio). The launch footage and the numbers on screen are real.*

A Mahony filter on the Sun Devil Rocketry flight computer aligned the rocket on the pad, then carried its attitude through flight on the gyro alone.

| Flight, 24 October 2026 | |
|---|---|
| Apogee, barometer | 2,115 m above the pad |
| Apogee, dead reckoning with the filter's attitude | 2,018 m above the pad (4.6% lower) |
| Peak speed, integrated from the accelerometer | 277 m/s |
| Peak acceleration in boost | 15.0 g |
| Burnout / apogee / deployment shock | 2.9 s / 18.1 s / 20.7 s after liftoff |
| Roll rate, gyro against onboard video | correlation 0.999, RMS difference 3.3°/s |
| Flight log | 4,598 rows over 188 s, one row every 41 ms |
| Apogee detection | **Missed.** See [What went wrong](#what-went-wrong) and [How it will be fixed](#how-it-will-be-fixed) |

## The problem

A rocket has no sensor that reads "which way am I pointing". It has to be fused from multiple sensors' data.

- **A gyro measures how fast the rocket turns.** Add up the turning and you get the angle. But small errors add up too, so the answer drifts. A gyro also cannot tell you where you started.
- **An accelerometer can show which way is up, but only at rest.** On the pad, the only thing it feels is the pad pushing back against gravity. That gives a clean "up".

In flight, the accelerometer lies. It does not measure gravity. It measures every force on the rocket *except* gravity:

- **Under thrust,** it feels the motor. "Up" appears to be wherever the nose points, even if the rocket is tilted.
- **In coast,** it feels drag, which points along the body and has nothing to do with "up".
- **Near apogee,** it feels almost nothing.

So the filter needs the accelerometer on the pad, and must ignore it in flight.

## The sensors

| | Sensor | What it measures | Used by the filter? |
|---|---|---|---|
| <img src="media/stills/sensor_imu.jpg" width="360" alt="The IMU on the board, labelled BMI270"> | **IMU**, BMI270 | Angular velocity up to ±2000°/s. Acceleration up to ±16 g | **Yes.** Gyro for the whole flight. Accelerometer on the pad only |
| <img src="media/stills/sensor_mag.jpg" width="360" alt="The magnetometer on the board, labelled BMM150"> | **Magnetometer**, BMM150 | Direction of the magnetic field. Values are raw and uncalibrated | No. Logged only |
| <img src="media/stills/sensor_baro.jpg" width="360" alt="The barometer on the board, labelled BMP390"> | **Barometer**, BMP390 | Air pressure, turned into altitude | No. Used for apogee detection |
| <img src="media/stills/sensor_gps.jpg" width="360" alt="The GPS receiver on the board, labelled u-blox MAX-8C"> | **GPS**, u-blox MAX-8C | Position and ground speed. Updates dropped out in flight | No |

An STM32H750 microcontroller reads the sensors and runs the filter. The magnetometer is not fused, so heading is relative to the start, not to true north.

## How the filter works

The filter stores attitude as a quaternion, $q$. This is four numbers that describe a rotation from the rocket's body frame to the world frame. Each update has four steps.

```mermaid
flowchart TD
    G["Gyro<br/>angular velocity"] --> SUM["3. Correct<br/>add Kp × error to the angular velocity"]
    A["Accelerometer"] --> GATE{"On the pad, and<br/>0.85 g to 1.15 g?"}
    GATE -- "yes" --> CMP["2. Compare<br/>measured up × predicted up"]
    GATE -- "no: gyro only" --> SUM
    Q[("Attitude q")] --> PRED["1. Predict<br/>where should up be?"]
    PRED --> CMP
    CMP -- "error" --> SUM
    SUM --> INT["4. Integrate and normalise"]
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

## The flight in states

One line in the firmware decides when the accelerometer is trusted. It sits outside the filter, where the filter is called:

```c
use_accel = get_fc_state() <= FC_STATE_LAUNCH_DETECT;
```

[Sun Devil Rocketry `sensor.c`, line 525](https://github.com/SunDevilRocketry/mod/blob/f3f4bef522489b06893c1f183704b4cbdb288142/sensor/sensor.c#L525)

```mermaid
stateDiagram-v2
    direction TB
    state "Accelerometer correction ON" as ON {
        direction TB
        [*] --> IDLE
        IDLE --> CALIB
        CALIB --> LAUNCH_DETECT
    }
    state "Accelerometer correction OFF, gyro only" as OFF {
        direction TB
        ASCENT --> COAST: burnout
        COAST --> APOGEE: missed on this flight
        APOGEE --> DESCENT
    }
    LAUNCH_DETECT --> ASCENT: launch detected
```

| State | Time after liftoff | What happens | What the filter does |
|---|---|---|---|
| **LAUNCH_DETECT** | before 0 s | The rocket stands on the pad, waiting for launch | The accelerometer levels the estimate. Samples outside 0.85 g to 1.15 g are ignored |
| **ASCENT** | about 0 to 2.9 s | The motor burns. Up to 15.0 g, up to 277 m/s, and the roll builds up | Accelerometer correction switches **off**. The last pad attitude is the starting point, then gyro only |
| **COAST** | from 2.9 s | Drag slows the rocket and the roll dies away | Gyro only. The state check matters most here |
| **APOGEE** | should have started at 18.1 s | The rocket tips over | Never entered. The computer missed it and stayed in COAST, still gyro only |

Why does coast matter most? For part of it, drag on the airframe is about 1 g. That passes the filter's 0.85 g to 1.15 g check, so drag looks just like gravity. Only the state check keeps it out.

![Onboard view close to apogee, with the logged attitude, sensor values and COAST state overlaid](media/stills/hud_tipover.jpg)

*Tipping over, 17.4 s after liftoff. The attitude view draws the quaternion logged on the rocket.*

## Did it work?

**Roll is verified. Tilt is not independently verified yet.**

![Three plots: roll rate from video and gyro, height from barometer and dead reckoning, and attitude error with the accelerometer on and off](media/evidence.png)

**Top: the camera agrees with the gyro.** Roll rate was measured from the ground turning in the onboard video. From 3.8 to 16.3 s after liftoff, total roll was 1,593° by gyro and 1,613° by video, 1.2% apart.
- *Proves:* the roll rate fed to the filter was right. The logged quaternion turns at that same rate, with a slope of 1.001 against the gyro.
- *Does not prove:* tilt. The camera check covers roll only. The clock offset between the video and the log was fitted using this same signal. The ejection flash and the 16 g spike at separation then lined up with it.

**Middle: dead reckoning lands close.** Accelerometer data, rotated by the filter's attitude and summed twice, peaks 4.6% below the barometer.
- *Proves:* the attitude was not badly wrong.
- *Does not prove:* a precise tilt. The rocket flew nearly straight up, so this is weak evidence.

**Bottom: switching the accelerometer off was the right call.** This is a replay of the log on a PC. With correction left on, the nose direction is thrown up to 23° off the logged attitude.
- *Proves:* the state check protected the estimate. Drag got through the 0.85 g to 1.15 g check, as described above.
- *Does not prove:* that the logged attitude was true. It is the reference here, not the truth.
- *Same code, both ways:* 12 s into the log, the flight C code's nose direction is 3.85° off with correction off, and 21.46° off with it on.
- *About the blue line:* it is not the flight code. It is a finer integration of the logged gyro, and it stays within 4.2° of the logged nose direction. The flight C code, replayed at the log's slow rate, reaches 9.8° just before deployment, because one 41 ms step can cover almost 18° of roll. This suggests the filter ran faster in flight than it was logged.

![Total roll from the magnetometer plotted over total roll from the gyro](media/mag_roll.png)

**The magnetometer agrees too.** From liftoff to near apogee, its direction turns through 2,615°. The gyro gives 2,619°.
- *Proves:* a second sensor, which the filter never uses, saw the same amount of roll.
- *Does not prove:* heading or tilt. The values are raw and uncalibrated, so each axis was scaled to its own swing first. The starting angle and the direction of the turn were matched to the gyro.

**Next step:** measure the horizon angle in the video, from about 16 to 20 s after liftoff, and compare it with the filter's tilt.

## What went wrong

### The computer missed apogee

The state stayed at COAST for the whole descent.

- **How it should work:** [the detector](https://github.com/SunDevilRocketry/Flight-Computer-Firmware/blob/v2.7.0/app/rev2/state_transition.c#L136-L168) waits for a set number of altitude samples in a row, each lower than the last. Any sample that is not lower resets the count to zero.
- **Likely cause:** the loop ran faster than the barometer updated. A repeated reading counts as "not lower", so the count kept resetting. The log supports this: it holds 16 falling samples in a row, and the detector still never fired. The other explanation is that the required count was set above 16. The setting and the loop rate still need to be confirmed.
- **Fix:** detect apogee from fused vertical velocity instead of falling altitude samples. See [How it will be fixed](#how-it-will-be-fixed).
- **What not to do:** a simple "10 m below the highest point" rule is not safe. In this log it triggers falsely early in the flight, because of the pressure error below.

### The barometer was wrong in boost

At burnout, the barometer read about 600 m higher than dead reckoning.

- **Likely cause:** fast air flowing over the pressure port lowers the pressure there, and low pressure looks like high altitude. This has not been tested.
- **Fix:** do not use barometer altitude for decisions during boost and early coast. Use inertial height there. Review the size and position of the port.

### The magnetometer units are wrong

The logged Z value sits near −1,400 µT. That is far beyond Earth's field.

- **Likely cause:** [one line of the conversion code](https://github.com/SunDevilRocketry/mod/blob/f3f4bef522489b06893c1f183704b4cbdb288142/sensor/sensor.c#L971) multiplies an offset by 128. That would produce an error like this. This is a strong inference, not proof.
- **Fix:** correct the conversion, which v2.7.1-RC1 rewrote. Then calibrate the sensor inside the rocket before using it for heading.

### Smaller things to improve

- **The accelerometer hit its 16 g limit** for single samples at deployment and later. It did not saturate in boost.
- **The filter's integration step is first order.** The exact rotation, using the sine and cosine of the half angle, would be better at high roll rates. The MEKF already does this.

## How it will be fixed

The plan is to detect apogee from a fused vertical velocity: the moment it drops below zero, the rocket is falling. Two filters work together. Neither is in the flight firmware yet. Both have been tested on this flight's log.

```mermaid
flowchart TD
    G["Gyro"] --> M["MEKF<br/>attitude and gyro bias"]
    A["Accelerometer"] -- "pad only" --> M
    A --> R["Rotate to vertical,<br/>remove gravity"]
    M -- "attitude" --> R
    R --> K["Height and velocity<br/>Kalman filter"]
    B["Barometer"] --> K
    K --> AP["Apogee: velocity below zero<br/>for 5 updates in a row"]
```

**1. The MEKF gives attitude.** This is the multiplicative extended Kalman filter from [guidance-navigation-control](https://github.com/bjornhbengtsson/guidance-navigation-control), copied into [`mekf/`](mekf/mekf.c). It does the same job as the Mahony filter, with two extras. It estimates the gyro's bias, and it tracks how uncertain it is. It also turns the attitude with the exact rotation:

```math
q \leftarrow q \otimes \delta q\big((\boldsymbol{\omega} - \hat{\mathbf{b}}_g)\,\Delta t\big)
```

**2. A small Kalman filter gives height and velocity.** The MEKF does not estimate these, so a second filter does. First it predicts height $h$ and velocity $v$ from the vertical acceleration:

```math
v \leftarrow v + a_{up}\,\Delta t, \qquad h \leftarrow h + v\,\Delta t + \tfrac{1}{2}\,a_{up}\,\Delta t^2
```

Then it pulls both toward the barometer height $z$. The gains $K_h$ and $K_v$ say how much to trust it:

```math
h \leftarrow h + K_h\,(z - h), \qquad v \leftarrow v + K_v\,(z - h)
```

**3. The barometer is doubted at speed.** Its assumed error grows with speed squared, as airflow pressure does. In boost the filter mostly ignores it. Near apogee the rocket is slow, so the barometer counts again.

```math
\sigma_{baro} = \sqrt{\sigma_0^2 + (k\,v^2)^2}
```

### It would have caught this apogee

![Two plots from the replay: fused height against the barometer, and fused vertical velocity crossing zero near apogee](media/apogee_mekf.png)

[`analysis/apogee_mekf.py`](analysis/apogee_mekf.py) runs the MEKF C code and the height filter through the flight log one row at a time. They never look ahead. The MEKF starts from the pad accelerometer, not from the logged attitude.

| Detector, replayed on this flight | Apogee declared, after liftoff |
|---|---|
| *Barometer peak, for reference* | *18.07 s* |
| **MEKF and fused velocity** | **18.43 s**, which is 2.27 s before the deployment shock |
| Flown rule, 2 falling samples in a row | 3.02 s. False trigger, just after burnout |
| Flown rule, 3 in a row | 19.09 s |
| Flown rule, 5 in a row | 21.34 s. After the deployment shock |
| Flown rule, 16 in a row | 87.77 s |
| What flew | Never |

The flown-rule rows check each log row once. A count of 3 would have worked here, but it has little margin: 2 triggers falsely, and 5 is too late.

**It does not depend on careful tuning.** The replay was repeated with 972 settings. They include accelerometer errors of ±0.5 m/s² and gyro errors of ±0.5°/s. Apogee was declared between 17.94 s and 20.15 s. Every one was before the deployment shock, and none triggered falsely in boost or early coast.

**What this does not prove:**
- **That the MEKF is needed for this.** With the logged Mahony attitude, the same rule also declares apogee at 18.43 s. The fused velocity is what fixes the missed apogee. The MEKF's up direction stays within 5.0° of the logged one until deployment.
- **That it works on other flights.** This is one flight, replayed on a PC at the log's rate. The barometer error model was sized from this same flight.
- **That it is ready to fly.** It has not run on the flight computer. The first replay found a bug in the MEKF: its uncertainty grew without limit while the rocket spun, and the filter stopped about 75 s after liftoff. That is [now fixed](https://github.com/bjornhbengtsson/guidance-navigation-control/commit/f7569defca3e07f69770b3aa07282753a7ad70fb), and the filter runs through all 4,598 rows of the log.

A barometer check and a timer should stay as backups.

## Run it yourself

You need Python 3.10 or newer, and `gcc`. Use a bash shell.

```bash
pip install -r requirements.txt
cd analysis && gcc -O2 -I../firmware_as_flown -Ireplay ../firmware_as_flown/mahony.c ../firmware_as_flown/math_sdr.c replay/replay.c -lm -o replay/replay && gcc -O2 -I../firmware_as_flown -I../mekf -Ireplay ../mekf/mekf.c ../firmware_as_flown/math_sdr.c replay/mekf_replay.c -lm -o replay/mekf_replay
python evidence.py && python plots.py && python mag_roll.py && python apogee_mekf.py
```

The first command installs the Python packages. The second compiles the flight filter and the MEKF for your computer. The third prints the numbers behind "Did it work?" and "How it will be fixed", and redraws the plots in `media/`. A [GitHub Action](.github/workflows/analysis.yml) runs the same steps on every push.

| Folder | What is in it |
|---|---|
| `firmware_as_flown/` | The filter, unmodified, from Sun Devil Rocketry `mod` commit `f3f4bef` |
| `mekf/` | The MEKF for the apogee fix. Not flown |
| `analysis/` | The evidence scripts and the C replays |
| `data/` | The flight log |
| `media/` | The film, plots, stills and raw onboard video |
| `hud/`, `labels/`, `sound/`, `blender/` | The code that made the film |

## Credits

- **Bjorn Bengtsson:** gyro propagation, proportional correction, accelerometer gating, integral term and anti-windup, status codes and tests. Also the MEKF, and the analysis and film in this repo.
- **Nicholas Armistead:** gravity-vector sign change, shared vector math, disabling the yaw integral, and firmware integration.
- **Sun Devil Rocketry avionics team:** the board, drivers and state machine.
- **Joseph Vu:** the rocket.
- **Joseph Quam:** the avionics bay.

A portable version of the Mahony filter, with unit tests, is in [guidance-navigation-control](https://github.com/bjornhbengtsson/guidance-navigation-control). It uses the opposite sign for the world reference, so do not mix the two without converting.

## Licence

Code is under the [BSD-3-Clause licence](LICENSE). The flight firmware is copyright Sun Devil Rocketry. See [NOTICE](NOTICE) for what came from where, and for the files the licence does not cover.
