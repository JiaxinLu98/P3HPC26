#!/bin/bash
# Environment probe for running the WebGPU CSPA study on an HPC node
# (written for ALCF Polaris; harmless everywhere — read-only checks).
#
# Run on BOTH the login node and an interactive compute job:
#   bash tools/polaris_probe.sh
# The verdict at the end tells which execution paths are viable:
#   Path A: Deno (wgpu, native)        — needs Vulkan ICD + deno + subgroups
#   Path B: headless Chrome (browser)  — needs Vulkan ICD + apptainer/chrome
#   CUDA baseline                       — needs nvcc/cuda module only
set -u

section() { printf '\n===== %s =====\n' "$1"; }

section "host"
hostname; uname -srm
grep -m1 PRETTY /etc/os-release 2>/dev/null
ldd --version 2>/dev/null | head -1   # Chrome needs glibc >= ~2.31

section "GPU / driver"
if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader
else
    echo "nvidia-smi NOT FOUND (login node? try inside a compute job)"
fi

section "Vulkan ICD (THE gating check — all WebGPU paths need it)"
found_icd=0
for d in /usr/share/vulkan/icd.d /etc/vulkan/icd.d ${VK_ICD_FILENAMES:-} ${VULKAN_SDK:-}/etc/vulkan/icd.d; do
    [ -d "$d" ] && ls "$d" 2>/dev/null | grep -i nvidia && found_icd=1
done
ldconfig -p 2>/dev/null | grep -m2 libvulkan || echo "libvulkan not in ldconfig"
if command -v vulkaninfo >/dev/null; then
    vulkaninfo --summary 2>/dev/null | grep -E "deviceName|apiVersion" | head -6
else
    echo "vulkaninfo not installed (ICD file check above is authoritative)"
fi
[ $found_icd -eq 1 ] && echo "VERDICT: NVIDIA Vulkan ICD PRESENT" \
                     || echo "VERDICT: NVIDIA Vulkan ICD MISSING -> no WebGPU on this node (CUDA baseline only)"

section "Deno (Path A)"
if command -v deno >/dev/null; then
    deno --version | head -1
    # WebGPU adapter + the feature our set-ops hard-require.
    deno eval --unstable-webgpu '
        const a = await navigator.gpu?.requestAdapter({powerPreference:"high-performance"});
        if (!a) { console.log("deno: NO ADAPTER"); Deno.exit(0); }
        console.log("deno adapter:", a.info?.vendor, a.info?.architecture);
        console.log("deno subgroups:", a.features.has("subgroups"));
        console.log("deno timestamp-query:", a.features.has("timestamp-query"));
    ' 2>&1 | tail -4
else
    echo "deno not found. Install (login node, has internet):"
    echo "  curl -fsSL https://deno.land/install.sh | sh   # lands in ~/.deno/bin"
fi

section "Apptainer / Chrome (Path B)"
command -v apptainer >/dev/null && apptainer --version || \
  { command -v singularity >/dev/null && singularity --version || echo "apptainer/singularity not found (try: module load apptainer)"; }
command -v google-chrome >/dev/null && google-chrome --version || echo "no system chrome (expected; use the container)"

section "Node / build tools"
command -v node >/dev/null && node --version || echo "node not found (module load or use container)"
command -v git >/dev/null && git --version | head -1
command -v cmake >/dev/null && cmake --version | head -1
command -v nvcc >/dev/null && nvcc --version | tail -1 || echo "nvcc not in PATH (module load cuda / PrgEnv)"

section "verdict summary"
echo "1. Vulkan ICD present?      -> gates Path A and B entirely"
echo "2. deno subgroups: true?    -> Path A viable (engine runs as-is via thin shim)"
echo "3. apptainer available?     -> Path B viable (browser-on-A100 data point)"
echo "4. nvcc available?          -> CUDA gdlog baseline viable regardless"
