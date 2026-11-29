#!/usr/bin/env bash
# Host-side read-only report. No PCI writes, module changes or GPU allocations.
set -euo pipefail
script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "${CONFIG_FILE:-$script_dir/config.sh}"
if [[ ${1:-} == --help ]]; then
  echo 'Usage: sudo env SINGLE_GPU=3 GDR_NICS=mlx5_2,mlx5_3 bash scripts/mooncake_experiments/run.sh --inspect-gdr'
  echo 'Reads selected endpoints, upstream PCIe bridges, ACS/link state, GPU memory and driver versions.'
  exit 0
fi
[[ $SINGLE_GPU =~ ^[0-9]+$ ]] || { echo 'Select one physical SINGLE_GPU'; exit 2; }
command -v nvidia-smi >/dev/null
declare -A seen=()
declare -a devices=()
collect_path() {
  local real part
  if [[ ! -e $1 ]]; then echo "Missing sysfs device: $1"; return; fi
  real=$(readlink -f -- "$1")
  echo "PCIe path: $real"
  local -a parts
  IFS=/ read -r -a parts <<< "$real"
  for part in "${parts[@]}"; do
    if [[ $part =~ ^[[:xdigit:]]{4}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[0-7]$ &&
          -z ${seen[$part]:-} ]]; then
      seen[$part]=1
      devices+=("$part")
    fi
  done
}
echo '=== Host / kernel ==='
uname -r
cat /proc/cmdline
if (( EUID != 0 )); then
  echo 'Non-root report: extended PCI capabilities/kernel messages may be unavailable.'
fi
echo "=== GPU $SINGLE_GPU identity / memory / BAR1 ==="
nvidia-smi --id="$SINGLE_GPU" --query-gpu=index,uuid,name,pci.bus_id,driver_version --format=csv,noheader
nvidia-smi -q --id="$SINGLE_GPU" -d MEMORY || true
bus=$(nvidia-smi --id="$SINGLE_GPU" --query-gpu=pci.bus_id --format=csv,noheader)
bus=${bus,,}
bus=${bus//[[:space:]]/}
bus=${bus: -12}
[[ $bus =~ ^[[:xdigit:]]{4}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[0-7]$ ]] || {
  echo "Unexpected GPU PCI address: $bus"; exit 2;
}
collect_path "/sys/bus/pci/devices/$bus"
IFS=, read -r -a nics <<< "${GDR_NICS:-mlx5_2,mlx5_3}"
for nic in "${nics[@]}"; do
  [[ $nic =~ ^[a-zA-Z0-9_-]+$ ]] || { echo "Invalid NIC name: $nic"; exit 2; }
  echo "=== RDMA $nic ==="
  for attribute in fw_ver device/numa_node ports/1/state ports/1/rate; do
    path="/sys/class/infiniband/$nic/$attribute"
    if [[ -r $path ]]; then printf '%s: ' "$attribute"; cat "$path"; fi
  done
  collect_path "/sys/class/infiniband/$nic/device"
done
echo '=== Selected endpoints and upstream bridges ==='
if command -v lspci >/dev/null; then
  for device in "${devices[@]}"; do
    echo "--- $device ---"
    lspci -D -s "$device" -vv 2>&1 |
      awk 'NR == 1 || /ACSCap:|ACSCtl:|LnkSta:|DevSta:|UESta:|CESta:|Kernel driver in use:|Capabilities: <access denied>|Region .*Memory/' || true
  done
else
  echo 'lspci is unavailable; PCI capability details could not be read.'
fi
echo '=== Driver / OFED information ==='
if [[ -r /proc/driver/nvidia/version ]]; then cat /proc/driver/nvidia/version; fi
if command -v ofed_info >/dev/null; then ofed_info -s || true; fi
if command -v modinfo >/dev/null; then
  for module in mlx5_core mlx5_ib nvidia_peermem; do
    echo "--- $module ---"
    modinfo -F version "$module" 2>&1 || true
    modinfo -F vermagic "$module" 2>&1 || true
  done
fi
echo '=== IOMMU / peer-memory kernel messages (last 25 matching lines) ==='
if (( EUID == 0 )); then
  dmesg | grep -Ei 'IOMMU|DMAR|nvidia[_-]peermem|peer.?memory' | tail -n 25 || true
else
  echo 'Not collected without root access.'
fi
echo 'Absent ACS lines alone do not prove ACS is disabled; check capability access and device support.'
echo 'Read-only report complete.'
