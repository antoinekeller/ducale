# Source of truth for what goes where on the Jetson. Sourced by deploy.sh.
#
# Format:  target | repo path | destination on the Jetson | mode | owner
# A "target" groups files that are deployed (and restarted) together.

# The Qwen drone-command model: the folder models/runs/<QWEN_RUN>/merged (scripts/thor.sh pull <QWEN_RUN>) is copied to
# MODEL_DIR/<QWEN_RUN> on the Jetson by the "model" target (which also writes MODEL_DIR/current = the run name). ducale.service loads
# that run at boot (it reads `current`); without the service `ducale` loads it itself when it starts. drone-ai holds the VLM only (--no-llm).
# Older runs stay on the Jetson (deploy never deletes).
QWEN_RUN="qwen05_v22"
MODEL_DIR="/home/nano/drone-ai/models"

MANIFEST=(
  "video|platform/jetson/services/video-streaming/video-rtsp.py|/usr/local/bin/video-rtsp.py|755|root"
  "video|platform/jetson/services/video-streaming/video-streaming.service|/etc/systemd/system/video-streaming.service|644|root"
  "video|platform/jetson/services/video-streaming/video-keepalive.service|/etc/systemd/system/video-keepalive.service|644|root"

  "mavlink|platform/jetson/services/mavlink-router/main.conf|/etc/mavlink-router/main.conf|644|root"
  "mavlink|platform/jetson/services/mavlink-router/mavlink-router.service|/etc/systemd/system/mavlink-router.service|644|root"
  "mavlink|platform/jetson/services/mavlink-router/logger.conf|/etc/mavlink-router/logger.conf|644|root"
  "mavlink|platform/jetson/services/mavlink-router/mavlink-logger.service|/etc/systemd/system/mavlink-logger.service|644|root"

  # the Jetson has no battery clock and no network at the field: this sets it from the autopilot's GPS time (platform/jetson/README.md, "Clock")
  "clock|platform/jetson/services/clock-sync/clock-sync.py|/usr/local/bin/clock-sync.py|755|root"
  "clock|platform/jetson/services/clock-sync/clock-sync.service|/etc/systemd/system/clock-sync.service|644|root"

  # logs the hotspot's Wi-Fi quality, the load, temperatures, supply voltage and power mode to /var/log/wifi-monitor (platform/jetson/README.md, "Wi-Fi monitor")
  "wifi|platform/jetson/services/wifi-monitor/wifi-monitor.py|/usr/local/bin/wifi-monitor.py|755|root"
  "wifi|platform/jetson/services/wifi-monitor/wifi-monitor.service|/etc/systemd/system/wifi-monitor.service|644|root"

  # the web server on port 80: a Status tab (CPU, GPU, memory, services, hotspot) and an API tab (Swagger UI on the camera API); reads the numbers with wifi-monitor.py's sampler
  "webserver|platform/jetson/services/webserver/webserver.py|/usr/local/bin/webserver.py|755|root"
  "webserver|platform/jetson/services/webserver/webserver.service|/etc/systemd/system/webserver.service|644|root"
  # the API tab: the spec of the camera API and the Swagger UI files (swagger-ui-dist 5.36.0, Apache-2.0, vendored: the Jetson is often offline)
  "webserver|platform/jetson/services/webserver/openapi.yaml|/usr/local/share/webserver/openapi.yaml|644|root"
  "webserver|platform/jetson/services/webserver/swagger-ui/swagger-ui-bundle.js|/usr/local/share/webserver/swagger-ui/swagger-ui-bundle.js|644|root"
  "webserver|platform/jetson/services/webserver/swagger-ui/swagger-ui.css|/usr/local/share/webserver/swagger-ui/swagger-ui.css|644|root"
  "webserver|platform/jetson/services/webserver/swagger-ui/swagger-ui-bundle.js.LICENSE.txt|/usr/local/share/webserver/swagger-ui/swagger-ui-bundle.js.LICENSE.txt|644|root"
  "webserver|platform/jetson/services/webserver/swagger-ui/LICENSE|/usr/local/share/webserver/swagger-ui/LICENSE|644|root"
  "webserver|platform/jetson/services/webserver/swagger-ui/NOTICE|/usr/local/share/webserver/swagger-ui/NOTICE|644|root"

  # keep the journal across reboots (it is in RAM by default: the logs of a flight day were lost)
  "journal|platform/jetson/services/journald/persistent.conf|/etc/systemd/journald.conf.d/persistent.conf|644|root"

  "vlm|platform/jetson/services/vlm/vlm_api.py|/home/nano/vlm/vlm_api.py|664|nano"

  # the model server that actually runs: moondream2 (int8) + the Qwen drone-command model in one process, see
  # docs/drone-ai.md (it replaced the original fp16 vlm-server.py, since removed).
  "ai|platform/jetson/services/drone-ai/drone_ai_server.py|/home/nano/drone-ai/drone_ai_server.py|664|nano"
  "ai|platform/jetson/services/drone-ai/int8_loader.py|/home/nano/drone-ai/int8_loader.py|664|nano"
  "ai|platform/jetson/services/drone-ai/int8_kernels.py|/home/nano/drone-ai/int8_kernels.py|664|nano"
  "ai|platform/jetson/services/drone-ai/decode_graph.py|/home/nano/drone-ai/decode_graph.py|664|nano"
  "ai|platform/jetson/services/drone-ai/warmup.jpg|/home/nano/drone-ai/warmup.jpg|664|nano"      # the fixed picture of the VLM warm-up
  "ai|platform/jetson/services/drone-ai/drone-ai.service|/etc/systemd/system/drone-ai.service|644|root"

  # ducale: natural language -> the Qwen endpoint -> safety gate -> MAVLink (mavlink-router) and the camera API.
  # A python package deployed to /home/nano/drone-ai/ducale/, started by the launcher /home/nano/drone-ai/bin/ducale.
  # No service: run `ducale`. Deploy never deletes: files of earlier layouts (drone_chat, drone_chat.py, drone_exec.py, ...)
  # stay on the Jetson until removed by hand, see docs/ducale.md.
  "ducale|ducale/bin/ducale|/home/nano/drone-ai/bin/ducale|775|nano"
  "ducale|ducale/__init__.py|/home/nano/drone-ai/ducale/__init__.py|664|nano"
  "ducale|ducale/qwen/__init__.py|/home/nano/drone-ai/ducale/qwen/__init__.py|664|nano"
  "ducale|ducale/onboard/__init__.py|/home/nano/drone-ai/ducale/onboard/__init__.py|664|nano"
  "ducale|ducale/tui/__init__.py|/home/nano/drone-ai/ducale/tui/__init__.py|664|nano"
  "ducale|ducale/__main__.py|/home/nano/drone-ai/ducale/__main__.py|664|nano"
  "ducale|ducale/cli.py|/home/nano/drone-ai/ducale/cli.py|664|nano"
  "ducale|ducale/errors.py|/home/nano/drone-ai/ducale/errors.py|664|nano"
  "ducale|ducale/geo/__init__.py|/home/nano/drone-ai/ducale/geo/__init__.py|664|nano"
  "ducale|ducale/geo/geometry.py|/home/nano/drone-ai/ducale/geo/geometry.py|664|nano"
  "ducale|ducale/language.py|/home/nano/drone-ai/ducale/language.py|664|nano"
  "ducale|ducale/devices/__init__.py|/home/nano/drone-ai/ducale/devices/__init__.py|664|nano"
  "ducale|ducale/devices/link.py|/home/nano/drone-ai/ducale/devices/link.py|664|nano"
  "ducale|ducale/devices/camera.py|/home/nano/drone-ai/ducale/devices/camera.py|664|nano"
  "ducale|ducale/geo/zoom.py|/home/nano/drone-ai/ducale/geo/zoom.py|664|nano"
  "ducale|ducale/onboard/tracker.py|/home/nano/drone-ai/ducale/onboard/tracker.py|664|nano"
  "ducale|ducale/onboard/recording.py|/home/nano/drone-ai/ducale/onboard/recording.py|664|nano"
  "ducale|ducale/geo/geolocate.py|/home/nano/drone-ai/ducale/geo/geolocate.py|664|nano"
  "ducale|ducale/geo/camera_model.json|/home/nano/drone-ai/ducale/geo/camera_model.json|664|nano"
  "ducale|ducale/executor.py|/home/nano/drone-ai/ducale/executor.py|664|nano"
  "ducale|ducale/safety.py|/home/nano/drone-ai/ducale/safety.py|664|nano"
  "ducale|ducale/tui/suggest.py|/home/nano/drone-ai/ducale/tui/suggest.py|664|nano"
  "ducale|ducale/agent.py|/home/nano/drone-ai/ducale/agent.py|664|nano"
  "ducale|ducale/events.py|/home/nano/drone-ai/ducale/events.py|664|nano"
  "ducale|ducale/qwen/backends.py|/home/nano/drone-ai/ducale/qwen/backends.py|664|nano"
  "ducale|ducale/qwen/local.py|/home/nano/drone-ai/ducale/qwen/local.py|664|nano"
  "ducale|ducale/qwen/graph.py|/home/nano/drone-ai/ducale/qwen/graph.py|664|nano"
  "ducale|ducale/qwen/worker.py|/home/nano/drone-ai/ducale/qwen/worker.py|664|nano"
  "ducale|ducale/devices/connect.py|/home/nano/drone-ai/ducale/devices/connect.py|664|nano"
  "ducale|ducale/tui/netlink.py|/home/nano/drone-ai/ducale/tui/netlink.py|664|nano"
  "ducale|ducale/tui/status.py|/home/nano/drone-ai/ducale/tui/status.py|664|nano"
  "ducale|ducale/tui/app.py|/home/nano/drone-ai/ducale/tui/app.py|664|nano"
  "ducale|ducale/tui/turn.py|/home/nano/drone-ai/ducale/tui/turn.py|664|nano"
  "ducale|ducale/tui/narration.py|/home/nano/drone-ai/ducale/tui/narration.py|664|nano"
  "ducale|ducale/registry.py|/home/nano/drone-ai/ducale/registry.py|664|nano"
  "ducale|ducale/tools/compact.py|/home/nano/drone-ai/ducale/tools/compact.py|664|nano"
  "ducale|ducale/tools/__init__.py|/home/nano/drone-ai/ducale/tools/__init__.py|664|nano"
  "ducale|ducale/tools/flight.py|/home/nano/drone-ai/ducale/tools/flight.py|664|nano"
  "ducale|ducale/tools/camera.py|/home/nano/drone-ai/ducale/tools/camera.py|664|nano"
  "ducale|ducale/tools/vision.py|/home/nano/drone-ai/ducale/tools/vision.py|664|nano"
  "ducale|ducale/tools/telemetry.py|/home/nano/drone-ai/ducale/tools/telemetry.py|664|nano"
  "ducale|ducale/tools/control.py|/home/nano/drone-ai/ducale/tools/control.py|664|nano"

  # ducale.service: the Qwen model, loaded once at boot and served on 127.0.0.1:8091 so that `ducale` starts at once (docs/ducale.md).
  # Its own target, so that changing the CLI never reloads the model; restart it after `deploy.sh model` (a new run).
  "qwen|ducale/qwen/server.py|/home/nano/drone-ai/ducale/qwen/server.py|664|nano"
  "qwen|platform/jetson/services/ducale/wait-for-vlm|/home/nano/drone-ai/bin/wait-for-vlm|775|nano"
  "qwen|platform/jetson/services/ducale/ducale.service|/etc/systemd/system/ducale.service|644|root"

  # the benchmark of the VLM on the Jetson (int8 / bf16, CUDA graph): a tool, run by hand with drone-ai stopped, never restarts anything
  "bench|platform/jetson/services/drone-ai/bench.py|/home/nano/drone-ai/bench.py|664|nano"
  # the same for the Qwen command model: generate() against a hand-written loop against a CUDA graph (a tool, run by hand with drone-ai stopped)
  "bench|platform/jetson/services/drone-ai/bench_qwen.py|/home/nano/drone-ai/bench_qwen.py|664|nano"


  "vision|platform/jetson/services/vision-api/vision-api.py|/usr/local/bin/vision-api.py|755|root"
  "vision|platform/jetson/services/vision-api/vision-api.service|/etc/systemd/system/vision-api.service|644|root"


  "network|platform/jetson/network/hotspot.service|/etc/systemd/system/hotspot.service|644|root"
  "network|platform/jetson/network/hotspot-dhcp.service|/etc/systemd/system/hotspot-dhcp.service|644|root"
  "network|platform/jetson/network/hotspot-net-fix.service|/etc/systemd/system/hotspot-net-fix.service|644|root"
  "network|platform/jetson/network/hotspot-net-fix.sh|/usr/local/sbin/hotspot-net-fix.sh|755|root"
  "network|platform/jetson/network/wifi-mode.sh|/usr/local/sbin/wifi-mode.sh|755|root"
  # brings the hotspot back when the Wi-Fi dongle drops off the USB bus and returns (platform/jetson/README.md, "Hotspot watchdog")
  "watchdog|platform/jetson/network/hotspot-watchdog.py|/usr/local/sbin/hotspot-watchdog.py|755|root"
  "watchdog|platform/jetson/network/hotspot-watchdog.service|/etc/systemd/system/hotspot-watchdog.service|644|root"
  "network|platform/jetson/network/dnsmasq-hotspot.conf|/etc/dnsmasq.d/hotspot.conf|644|root"
  # hostapd.conf holds the Wi-Fi passphrase: never deployed from here, see platform/jetson/network/hostapd.conf.example
)

# Services restarted when a file of the target changed. "network" is left out on
# purpose: restarting the hotspot drops your Wi-Fi link to the Jetson. Restart
# those by hand (over the USB link) when you change them.
declare -A RESTART=(
  [video]="video-streaming video-keepalive"
  [mavlink]="mavlink-router mavlink-logger"
  [clock]="clock-sync"
  [wifi]="wifi-monitor"
  [webserver]="webserver"    # the web page on port 80; no radio involved
  [journal]="systemd-journald"
  [watchdog]="hotspot-watchdog"      # restarting it does not touch the hotspot
  [vlm]="drone-ai"
  [ai]="drone-ai"
  [model]=""                # no restart here: ducale.service picks up a new run when it is restarted (deploy.sh qwen, or systemctl restart ducale)
  [qwen]="ducale"           # the model service: restarting it reloads the model (about 30 s)
  [bench]=""                # a tool run by hand
  [ducale]=""
  [vision]="vision-api"
  [network]=""
)
