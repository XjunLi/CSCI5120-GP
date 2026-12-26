#!/bin/bash
set -euo pipefail
umask 077
: "${WORK:?}" "${PY:?}"
mkdir -p "$WORK"
cd "$WORK"
exec 7>setup.lock
flock -w 900 7
name=Qwen3-4B-Instruct-2507-Q4_K_M.gguf
hash=3605803b982cb64aead44f6c1b2ae36e3acdb41d8e46c8a94c6533bc4c67e597
fetch_model() {
    if [[ ! -f "$name" ]]; then
        curl -fsSL -C - --retry 5 --retry-delay 5 --connect-timeout 20 --max-time 1200 --limit-rate 45M -o "$name.part" "https://huggingface.co/unsloth/Qwen3-4B-Instruct-2507-GGUF/resolve/a06e946bb6b655725eafa393f4a9745d460374c9/$name"
        echo "$hash  $name.part" | sha256sum -c -
        mv "$name.part" "$name"
    fi
    echo "$hash  $name" | sha256sum -c -
}
build_server() {
    if test -x build/bin/llama-server; then return; fi
    export PATH="$WORK/build-tools/bin:$PATH" PYTHONPATH="$WORK/build-tools" CUDACXX=/usr/local/cuda-13.0/bin/nvcc
    test -x "$CUDACXX"
    "$CUDACXX" --version
    if ! command -v cmake || ! command -v ninja; then
        if "$PY" -m pip --version; then
            "$PY" -m pip install --target "$WORK/build-tools" cmake==3.31.6 ninja==1.11.1.4
        else
            "$PY" -m venv "$WORK/tool-env"
            "$WORK/tool-env/bin/python" -m pip install --target "$WORK/build-tools" cmake==3.31.6 ninja==1.11.1.4
        fi
    fi
    if ! test -e src/.git; then git clone --quiet --depth 1 --branch b12359 https://github.com/ggml-org/llama.cpp.git src; fi
    git -C src rev-parse HEAD
    test "$(git -C src rev-parse --short=9 HEAD)" = b1b770d90
    cmake -S src -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF -DGGML_NATIVE=OFF -DLLAMA_BUILD_TOOLS=ON -DGGML_CCACHE=OFF
    cmake --build build --target llama-server -j "${SLURM_CPUS_PER_TASK:-4}"
}
fetch_model & modelpid=$!
build_server
wait "$modelpid"
build/bin/llama-server --version
build/bin/llama-server --list-devices
