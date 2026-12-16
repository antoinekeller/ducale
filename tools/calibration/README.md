# Camera calibration tools

1. **The board** (laptop): `.venv/bin/python tools/calibration/checkerboard.py --show` draws a 9x6 inner-corner checkerboard at the
   screen's resolution and shows it fullscreen (`checkerboard.py` regenerates `checkerboard_9x6.png` and its `.json`; the PNG is git-ignored). Measure one square with a
   ruler and put it in `square_mm_measured` of the `.json`.
2. **The capture** (Jetson, full resolution 3840x2160, no zoom, no crop): `capture.py` saves, by itself, the frames where the whole
   board is found, held still, in a pose not yet seen, and says what is still missing.

```
scp tools/calibration/capture.py nano-usb:~/calibration/        # first time: ssh nano-usb mkdir -p ~/calibration
ssh -t nano-usb
  sudo systemctl stop video-keepalive video-streaming         # the video service holds /dev/video0
  python3 ~/calibration/capture.py                            # frames in ~/calibration/<date-time>/, Ctrl-C ends early
  sudo systemctl start video-streaming video-keepalive        # give the camera back (video and the camera API are down until then)
rsync -a nano-usb:~/calibration/<date-time>/ calibration/<date-time>/
```

Needs OpenCV and numpy for the Jetson's `python3` (`sudo apt install python3-opencv python3-numpy` if missing). Lock the focus first
(the intrinsics depend on it); `capture.json` records the camera's controls. Intrinsics found at 3840x2160 give those of any other
output by scaling (and moving the principal point for a crop), so one calibration at full resolution serves every zoom window,
the 1280x720 stream included.
