#!/usr/bin/env bash
# Runs as root only inside the separate diagnostic container.
set -euo pipefail
tool_root=/opt/vllm-rdma-diag
source_dir=$tool_root/perftest-26.07.8
mkdir -p "$tool_root"
if [[ ! -f "$tool_root/build.complete" ]]; then
  command -v apt-get >/dev/null || { echo 'Diagnostic base must support apt-get'; exit 2; }
  export DEBIAN_FRONTEND=noninteractive
  apt-get -o Acquire::Retries=2 update
  apt-get -o Acquire::Retries=2 install -y --no-install-recommends \
    build-essential autoconf automake libtool pkg-config git ca-certificates \
    libibverbs-dev librdmacm-dev libibumad-dev libpci-dev
  if [[ ! -d "$source_dir" ]]; then
    git clone --depth 1 --branch 26.07.8 https://github.com/linux-rdma/perftest.git "$source_dir"
  fi
  cd "$source_dir"
  revision=$(git rev-parse HEAD)
  [[ $revision == a31f9ea* ]] || { echo "Unexpected perftest revision $revision"; exit 2; }
  cuda_header=/usr/local/cuda/include/cuda.h
  [[ -r $cuda_header ]] || { echo "Missing $cuda_header"; exit 2; }
  ./autogen.sh
  # Stub libraries are used only by the linker. No runtime stub RPATH is added.
  CUDA_H_PATH="$cuda_header" LDFLAGS="-L/usr/local/cuda/lib64/stubs ${LDFLAGS:-}" \
    ./configure --disable-cudart --disable-ibv_wr_api --disable-cq_ex
  make -j "$PERFTEST_BUILD_JOBS" ib_write_bw
  grep -q '^#define HAVE_CUDA 1' config.h
  grep -q '^#define HAVE_CUDA_DMABUF 1' config.h
  printf '%s\n' "$revision" > "$tool_root/build.complete"
fi
cd "$source_dir"
./ib_write_bw --help > "$RUN_DIR/perftest.help.txt" 2>&1
grep -q -- '--use_cuda=' "$RUN_DIR/perftest.help.txt"
grep -q -- '--use_cuda_dmabuf' "$RUN_DIR/perftest.help.txt"
cp "$tool_root/build.complete" "$RUN_DIR/perftest.commit.txt"
cp config.h "$RUN_DIR/perftest.config.h"
ldd ./ib_write_bw > "$RUN_DIR/perftest.ldd.txt"
dpkg-query -W 'libibverbs*' 'libmlx5*' 'librdmacm*' 'libibumad*' \
  > "$RUN_DIR/perftest.packages.txt" 2>&1 || true
echo 'CUDA and DMA-BUF support verified in the diagnostic binary'
