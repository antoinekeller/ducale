# Source of truth for what goes where on the Jetson. Sourced by deploy.sh.
#
# Format:  target | repo path | destination on the Jetson | mode | owner
# A "target" groups files that are deployed (and restarted) together.

MANIFEST=(
  "video|services/video-streaming/video-rtsp.py|/usr/local/bin/video-rtsp.py|755|root"
  "video|services/video-streaming/video-streaming.service|/etc/systemd/system/video-streaming.service|644|root"
  "video|services/video-streaming/video-keepalive.service|/etc/systemd/system/video-keepalive.service|644|root"

  "mavlink|services/mavlink-router/main.conf|/etc/mavlink-router/main.conf|644|root"
  "mavlink|services/mavlink-router/debug.conf|/etc/mavlink-router/debug.conf|644|root"
  "mavlink|services/mavlink-router/mavlink-router.service|/etc/systemd/system/mavlink-router.service|644|root"

  "vlm|services/vlm/vlm-server.py|/home/nano/vlm/vlm-server.py|664|nano"
  "vlm|services/vlm/vlm_api.py|/home/nano/vlm/vlm_api.py|664|nano"

  # the model server that actually runs: moondream2 (int8) + the Qwen drone-command model in one process, see
  # docs/drone-ai.md. vlm-server.py above is the original fp16 server, kept as reference; it is not started.
  "ai|services/drone-ai/drone_ai_server.py|/home/nano/drone-ai/drone_ai_server.py|664|nano"
  "ai|services/drone-ai/int8_loader.py|/home/nano/drone-ai/int8_loader.py|664|nano"
  "ai|services/drone-ai/vlm-server.service|/etc/systemd/system/vlm-server.service|644|root"

  # drone_chat: natural language -> the Qwen endpoint -> safety gate -> MAVLink (mavlink-router) and the camera API.
  # schema.py is the command language shared with the trainer, so it is deployed from llm/. No service: run `drone_chat`.
  "chat|services/drone-chat/drone_chat|/home/nano/drone-ai/drone_chat|775|nano"
  "chat|services/drone-chat/drone_chat.py|/home/nano/drone-ai/drone_chat.py|664|nano"
  "chat|services/drone-chat/drone_exec.py|/home/nano/drone-ai/drone_exec.py|664|nano"
  "chat|services/drone-chat/drone_link.py|/home/nano/drone-ai/drone_link.py|664|nano"
  "chat|services/drone-chat/drone_safety.py|/home/nano/drone-ai/drone_safety.py|664|nano"
  "chat|services/drone-chat/drone_camera.py|/home/nano/drone-ai/drone_camera.py|664|nano"
  "chat|llm/schema.py|/home/nano/drone-ai/schema.py|664|nano"

  # the `vlm` console: a plain HTTP client, so changing it never reloads the model
  "console|services/vlm/vlm|/home/nano/vlm/vlm|775|nano"

  "vision|services/vision-api/vision-api.py|/usr/local/bin/vision-api.py|755|root"
  "vision|services/vision-api/vision-api.service|/etc/systemd/system/vision-api.service|644|root"

  "image|services/image-server/image-server.service|/etc/systemd/system/image-server.service|644|root"

  "network|network/hotspot.service|/etc/systemd/system/hotspot.service|644|root"
  "network|network/hotspot-dhcp.service|/etc/systemd/system/hotspot-dhcp.service|644|root"
  "network|network/hotspot-net-fix.service|/etc/systemd/system/hotspot-net-fix.service|644|root"
  "network|network/hotspot-net-fix.sh|/usr/local/sbin/hotspot-net-fix.sh|755|root"
  "network|network/dnsmasq-hotspot.conf|/etc/dnsmasq.d/hotspot.conf|644|root"
  # hostapd.conf holds the Wi-Fi passphrase: never deployed from here, see network/hostapd.conf.example
)

# Services restarted when a file of the target changed. "network" is left out on
# purpose: restarting the hotspot drops your Wi-Fi link to the Jetson. Restart
# those by hand (over the USB link) when you change them.
declare -A RESTART=(
  [video]="video-streaming video-keepalive"
  [mavlink]="mavlink-router"
  [vlm]="vlm-server"
  [ai]="vlm-server"
  [console]=""
  [chat]=""
  [image]="image-server"
  [vision]="vision-api"
  [network]=""
)
