# Source of truth for what goes where on the Jetson. Sourced by deploy.sh.
#
# Format:  target | repo path | destination on the Jetson | mode | owner
# A "target" groups files that are deployed (and restarted) together.

# The Qwen drone-command model: the folder models/runs/<QWEN_RUN>/merged (scripts/thor.sh pull <QWEN_RUN>) is copied to
# MODEL_DIR/<QWEN_RUN> on the Jetson by the "model" target (which also writes MODEL_DIR/current = the run name). ducale.service loads
# that run at boot (it reads `current`); without the service `ducale` loads it itself when it starts. vlm-server holds the VLM only (--no-llm).
# Older runs stay on the Jetson (deploy never deletes).
QWEN_RUN="qwen05_v16"
MODEL_DIR="/home/nano/drone-ai/models"

MANIFEST=(
  "video|platform/jetson/services/video-streaming/video-rtsp.py|/usr/local/bin/video-rtsp.py|755|root"
  "video|platform/jetson/services/video-streaming/video-streaming.service|/etc/systemd/system/video-streaming.service|644|root"
  "video|platform/jetson/services/video-streaming/video-keepalive.service|/etc/systemd/system/video-keepalive.service|644|root"

  "mavlink|platform/jetson/services/mavlink-router/main.conf|/etc/mavlink-router/main.conf|644|root"
  "mavlink|platform/jetson/services/mavlink-router/debug.conf|/etc/mavlink-router/debug.conf|644|root"
  "mavlink|platform/jetson/services/mavlink-router/mavlink-router.service|/etc/systemd/system/mavlink-router.service|644|root"

  "vlm|platform/jetson/services/vlm/vlm-server.py|/home/nano/vlm/vlm-server.py|664|nano"
  "vlm|platform/jetson/services/vlm/vlm_api.py|/home/nano/vlm/vlm_api.py|664|nano"

  # the model server that actually runs: moondream2 (int8) + the Qwen drone-command model in one process, see
  # docs/drone-ai.md. vlm-server.py above is the original fp16 server, kept as reference; it is not started.
  "ai|platform/jetson/services/drone-ai/drone_ai_server.py|/home/nano/drone-ai/drone_ai_server.py|664|nano"
  "ai|platform/jetson/services/drone-ai/int8_loader.py|/home/nano/drone-ai/int8_loader.py|664|nano"
  "ai|platform/jetson/services/drone-ai/int8_kernels.py|/home/nano/drone-ai/int8_kernels.py|664|nano"
  "ai|platform/jetson/services/drone-ai/decode_graph.py|/home/nano/drone-ai/decode_graph.py|664|nano"
  "ai|platform/jetson/services/drone-ai/vlm-server.service|/etc/systemd/system/vlm-server.service|644|root"

  # ducale: natural language -> the Qwen endpoint -> safety gate -> MAVLink (mavlink-router) and the camera API.
  # A python package deployed to /home/nano/drone-ai/ducale/, started by the launcher /home/nano/drone-ai/bin/ducale.
  # No service: run `ducale`. Deploy never deletes: files of earlier layouts (drone_chat, drone_chat.py, drone_exec.py, ...)
  # stay on the Jetson until removed by hand, see docs/ducale.md.
  "ducale|ducale/bin/ducale|/home/nano/drone-ai/bin/ducale|775|nano"
  "ducale|ducale/__init__.py|/home/nano/drone-ai/ducale/__init__.py|664|nano"
  "ducale|ducale/__main__.py|/home/nano/drone-ai/ducale/__main__.py|664|nano"
  "ducale|ducale/cli.py|/home/nano/drone-ai/ducale/cli.py|664|nano"
  "ducale|ducale/errors.py|/home/nano/drone-ai/ducale/errors.py|664|nano"
  "ducale|ducale/geometry.py|/home/nano/drone-ai/ducale/geometry.py|664|nano"
  "ducale|ducale/language.py|/home/nano/drone-ai/ducale/language.py|664|nano"
  "ducale|ducale/link.py|/home/nano/drone-ai/ducale/link.py|664|nano"
  "ducale|ducale/camera.py|/home/nano/drone-ai/ducale/camera.py|664|nano"
  "ducale|ducale/zoom.py|/home/nano/drone-ai/ducale/zoom.py|664|nano"
  "ducale|ducale/tracking.py|/home/nano/drone-ai/ducale/tracking.py|664|nano"
  "ducale|ducale/geolocate.py|/home/nano/drone-ai/ducale/geolocate.py|664|nano"
  "ducale|ducale/camera_model.json|/home/nano/drone-ai/ducale/camera_model.json|664|nano"
  "ducale|ducale/executor.py|/home/nano/drone-ai/ducale/executor.py|664|nano"
  "ducale|ducale/safety.py|/home/nano/drone-ai/ducale/safety.py|664|nano"
  "ducale|ducale/agent.py|/home/nano/drone-ai/ducale/agent.py|664|nano"
  "ducale|ducale/events.py|/home/nano/drone-ai/ducale/events.py|664|nano"
  "ducale|ducale/backends.py|/home/nano/drone-ai/ducale/backends.py|664|nano"
  "ducale|ducale/qwen_worker.py|/home/nano/drone-ai/ducale/qwen_worker.py|664|nano"
  "ducale|ducale/connect.py|/home/nano/drone-ai/ducale/connect.py|664|nano"
  "ducale|ducale/tui.py|/home/nano/drone-ai/ducale/tui.py|664|nano"
  "ducale|ducale/registry.py|/home/nano/drone-ai/ducale/registry.py|664|nano"
  "ducale|ducale/compact.py|/home/nano/drone-ai/ducale/compact.py|664|nano"
  "ducale|ducale/tools/__init__.py|/home/nano/drone-ai/ducale/tools/__init__.py|664|nano"
  "ducale|ducale/tools/flight.py|/home/nano/drone-ai/ducale/tools/flight.py|664|nano"
  "ducale|ducale/tools/camera.py|/home/nano/drone-ai/ducale/tools/camera.py|664|nano"
  "ducale|ducale/tools/telemetry.py|/home/nano/drone-ai/ducale/tools/telemetry.py|664|nano"
  "ducale|ducale/tools/control.py|/home/nano/drone-ai/ducale/tools/control.py|664|nano"

  # ducale.service: the Qwen model, loaded once at boot and served on 127.0.0.1:8091 so that `ducale` starts at once (docs/ducale.md).
  # Its own target, so that changing the CLI never reloads the model; restart it after `deploy.sh model` (a new run).
  "qwen|ducale/qwen_server.py|/home/nano/drone-ai/ducale/qwen_server.py|664|nano"
  "qwen|platform/jetson/services/ducale/wait-for-vlm|/home/nano/drone-ai/bin/wait-for-vlm|775|nano"
  "qwen|platform/jetson/services/ducale/ducale.service|/etc/systemd/system/ducale.service|644|root"

  # moondream2 on TensorRT (experimental, not used by the service yet): ONNX export, engine build, runtime hooks and the
  # PyTorch-vs-TensorRT comparison tools, see docs/tensorrt.md. Engines are built on the Jetson (plans are specific to the GPU).
  "trt|platform/jetson/services/drone-ai/trt/bench.py|/home/nano/drone-ai/trt/bench.py|664|nano"
  "trt|platform/jetson/services/drone-ai/trt/build_all.sh|/home/nano/drone-ai/trt/build_all.sh|775|nano"
  "trt|platform/jetson/services/drone-ai/trt/memlog.sh|/home/nano/drone-ai/trt/memlog.sh|775|nano"
  "trt|platform/jetson/services/drone-ai/trt/build_engines.py|/home/nano/drone-ai/trt/build_engines.py|664|nano"
  "trt|platform/jetson/services/drone-ai/trt/run_bench.sh|/home/nano/drone-ai/trt/run_bench.sh|775|nano"
  "trt|platform/jetson/services/drone-ai/trt/check_modules.py|/home/nano/drone-ai/trt/check_modules.py|664|nano"
  "trt|platform/jetson/services/drone-ai/trt/common.py|/home/nano/drone-ai/trt/common.py|664|nano"
  "trt|platform/jetson/services/drone-ai/trt/compare_e2e.py|/home/nano/drone-ai/trt/compare_e2e.py|664|nano"
  "trt|platform/jetson/services/drone-ai/trt/engine.py|/home/nano/drone-ai/trt/engine.py|664|nano"
  "trt|platform/jetson/services/drone-ai/trt/export_onnx.py|/home/nano/drone-ai/trt/export_onnx.py|664|nano"
  "trt|platform/jetson/services/drone-ai/trt/modules.py|/home/nano/drone-ai/trt/modules.py|664|nano"
  "trt|platform/jetson/services/drone-ai/trt/noise_floor.py|/home/nano/drone-ai/trt/noise_floor.py|664|nano"
  "trt|platform/jetson/services/drone-ai/trt/quant_vision.py|/home/nano/drone-ai/trt/quant_vision.py|664|nano"
  "trt|platform/jetson/services/drone-ai/trt/noise_vision.py|/home/nano/drone-ai/trt/noise_vision.py|664|nano"
  "trt|platform/jetson/services/drone-ai/trt/runtime.py|/home/nano/drone-ai/trt/runtime.py|664|nano"
  "trt|platform/jetson/services/drone-ai/trt/test_vision.py|/home/nano/drone-ai/trt/test_vision.py|664|nano"

  # the `vlm` console: a plain HTTP client, so changing it never reloads the model
  "console|platform/jetson/services/vlm/vlm|/home/nano/vlm/vlm|775|nano"

  "vision|platform/jetson/services/vision-api/vision-api.py|/usr/local/bin/vision-api.py|755|root"
  "vision|platform/jetson/services/vision-api/vision-api.service|/etc/systemd/system/vision-api.service|644|root"

  "image|platform/jetson/services/image-server/image-server.service|/etc/systemd/system/image-server.service|644|root"

  "network|platform/jetson/network/hotspot.service|/etc/systemd/system/hotspot.service|644|root"
  "network|platform/jetson/network/hotspot-dhcp.service|/etc/systemd/system/hotspot-dhcp.service|644|root"
  "network|platform/jetson/network/hotspot-net-fix.service|/etc/systemd/system/hotspot-net-fix.service|644|root"
  "network|platform/jetson/network/hotspot-net-fix.sh|/usr/local/sbin/hotspot-net-fix.sh|755|root"
  "network|platform/jetson/network/dnsmasq-hotspot.conf|/etc/dnsmasq.d/hotspot.conf|644|root"
  # hostapd.conf holds the Wi-Fi passphrase: never deployed from here, see platform/jetson/network/hostapd.conf.example
)

# Services restarted when a file of the target changed. "network" is left out on
# purpose: restarting the hotspot drops your Wi-Fi link to the Jetson. Restart
# those by hand (over the USB link) when you change them.
declare -A RESTART=(
  [video]="video-streaming video-keepalive"
  [mavlink]="mavlink-router"
  [vlm]="vlm-server"
  [ai]="vlm-server"
  [model]=""                # no restart here: ducale.service picks up a new run when it is restarted (deploy.sh qwen, or systemctl restart ducale)
  [qwen]="ducale"           # the model service: restarting it reloads the model (about 30 s)
  [console]=""
  [trt]=""                  # nothing runs it as a service
  [ducale]=""
  [image]="image-server"
  [vision]="vision-api"
  [network]=""
)
