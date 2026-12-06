#!/bin/bash
# Put the big, read-at-boot files of the drone project on the NVMe instead of the SD card (run on the Jetson, as root).
#
# Why: the root filesystem is the SD card (/dev/mmcblk0p1), which reads at about 82 MB/s (measured 2026-12-06 with dd, O_DIRECT). The VLM's model.safetensors
# is 3.85 GB: 47 s of the 51 s "streamed 592 tensors" phase of every boot is that read. The NVMe next to it was unused.
#
# What it does:
#   1. (--format only) wipes /dev/nvme0n1p1 and makes a new ext4 labelled "data". Asks you to type the device name first.
#   2. mounts it on /data and copies, with rsync, the three directories below to /data/<name>.
#   3. adds to /etc/fstab: the NVMe on /data, and a bind mount of each copy over the original directory (all "nofail").
#      If the NVMe does not come up at boot, the original files on the SD card are simply visible again: nothing breaks, the boot is just slow.
#   4. mounts everything and checks that the same files are seen through the bind mounts.
# The SD copies are left in place (hidden under the mounts). To free the space later: umount the bind, delete the SD copy, mount again.
# Nothing is started or stopped: reboot afterwards. Run it again at will: every step is skipped when it is done.
set -euo pipefail

DEV=/dev/nvme0n1p1
MNT=/data
USER_HOME=/home/nano
DIRS=(".cache/huggingface" "vlm" "drone-ai/models")     # relative to USER_HOME; same names under /data

[ "$(id -u)" = 0 ] || { echo "run as root: sudo $0 [--format]"; exit 1; }
[ -b "$DEV" ] || { echo "$DEV not found"; exit 1; }
case "$(findmnt -no SOURCE /)" in /dev/nvme*) echo "the root is already on the NVMe: nothing to do"; exit 1;; esac

# the earlier read-only look at the disk may still be mounted
if findmnt -n "$DEV" >/dev/null && [ "$(findmnt -no TARGET "$DEV" | head -1)" = /mnt ]; then umount /mnt; fi

if [ "${1:-}" = "--format" ]; then
  if [ "$(blkid -s LABEL -o value "$DEV" 2>/dev/null || true)" = data ]; then
    echo "$DEV is already the 'data' filesystem: not formatting again"
  else
    findmnt -n "$DEV" >/dev/null && { echo "$DEV is mounted, not formatting"; exit 1; }
    echo "This ERASES $DEV (an old Ubuntu, $(lsblk -no SIZE "$DEV") ). Type its name to continue:"
    read -r answer
    [ "$answer" = "$DEV" ] || { echo "not confirmed"; exit 1; }
    mkfs.ext4 -F -L data "$DEV"
  fi
fi
[ "$(blkid -s LABEL -o value "$DEV" 2>/dev/null || true)" = data ] || { echo "$DEV is not the 'data' filesystem yet: run with --format"; exit 1; }

UUID=$(blkid -s UUID -o value "$DEV")
mkdir -p "$MNT"
grep -q "UUID=$UUID" /etc/fstab || echo "UUID=$UUID $MNT ext4 defaults,noatime,nofail,x-systemd.device-timeout=10 0 2" >> /etc/fstab
findmnt -n "$MNT" >/dev/null || mount "$MNT"

for d in "${DIRS[@]}"; do
  src="$USER_HOME/$d"; dst="$MNT/$d"
  [ -d "$src" ] || { echo "missing $src"; exit 1; }
  if findmnt -n "$src" >/dev/null; then echo "$src is already a mount: skipped"; continue; fi
  mkdir -p "$dst"
  echo "copying $src -> $dst ($(du -sh "$src" | cut -f1))"
  rsync -aHAX --info=stats1 "$src/" "$dst/"
  # same file list and sizes on both sides, or stop before touching fstab
  diff <(cd "$src" && find . -type f -printf '%p %s\n' | sort) <(cd "$dst" && find . -type f -printf '%p %s\n' | sort) >/dev/null \
    || { echo "the copy of $src differs from the original: not mounted"; exit 1; }
  grep -q " $src none bind" /etc/fstab || echo "$dst $src none bind,nofail 0 0" >> /etc/fstab
done
systemctl daemon-reload
mount -a
for d in "${DIRS[@]}"; do findmnt -n "$USER_HOME/$d" >/dev/null && echo "ok: $USER_HOME/$d is on the NVMe" || { echo "NOT mounted: $USER_HOME/$d"; exit 1; }; done
df -h "$MNT" | tail -1
echo "done. Reboot, then: systemd-analyze; journalctl -b -u vlm-server | grep -E 'loaded 208|ready'"
