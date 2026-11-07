# Simulation (to be built, phase 2)

PX4 SITL with Gazebo is how the flight code is tested without a vehicle. Nothing is automated here yet. What is
known from the work so far:

- Run PX4 in `~/Documents/PX4-Autopilot`: `PX4_GZ_WORLD=baylands make px4_sitl gz_x500` (Gazebo Harmonic, the
  basic x500 drone, the Baylands park world). Its onboard MAVLink port is UDP 14540, which is the default of
  `ducale/drone_chat.py --connect`.
- **Before connecting, make sure nothing else listens on UDP 14540.** An early test attached to a different
  running sim drone this way and sent it commands.
- The simulated vehicle has no camera API and no VLM, so `drone_chat --no-drone` or `--dry-run` cover the camera
  side today.

Planned content:

| piece | purpose |
|---|---|
| `run_sitl.sh` | start PX4 + Gazebo with the port check above |
| fake camera API | the `/view` and `/zoom_on` endpoints of `docs/zoom-api.md` and `docs/vision-api.md`, answered from canned or Gazebo frames |
| scripted missions | takeoff, move, rotate, zoom, land, run headless as regression tests |
| profiles | `sim` (SITL + fake camera), `sim+jetson` (SITL + the real camera and VLM), `bench` (real Pixhawk, props off), `flight` |
