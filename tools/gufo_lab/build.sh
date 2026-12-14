#!/usr/bin/env bash
# Build from the isolated, shape-checked Gufo 0.6B source tree, not the installed CLI.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../benchmarks/gufo-20261214"
test -f src/target/release/libgufo_rust.a
hip=src/models/qwen3_asr/hip
grep -q 'kHidden = 896;' "src/$hip/audio_encoder_runtime.cpp"
mkdir -p "lab/overlay/$hip"
sed '/^  ~TranscriptionHipRuntime();/a\  TranscriptionResult Draft(const TranscriptionRequest\&, std::vector<std::uint32_t>\&, std::size_t);' \
    "src/$hip/transcription_runtime.hpp" >"lab/overlay/$hip/transcription_runtime.hpp"
{
    sed '/^  bool RunLiveChunkPass(/,/^  }$/ {
      s/std::string\* error) {/std::string* error, std::span<const std::uint32_t> prefix = {}) {/
      /prompt = BuildPromptLocked(context, language, expected);/a\        prompt.insert(prompt.end(), prefix.begin(), prefix.end());
    }' "src/$hip/transcription_runtime.cpp"
    echo
    echo '#include "draft.cpp"'
} > lab/overlay/runtime.cpp
grep -Fq 'prompt.insert(prompt.end(), prefix.begin(), prefix.end());' lab/overlay/runtime.cpp
ln -sfn ../src lab/src
ln -sfn "$here/worker.cpp" lab/worker.cpp
ln -sfn "$here/draft.cpp" lab/overlay/draft.cpp
sed -e 's/gufo06/gufo-draft/g;s/driver.cpp/worker.cpp/;s@[$]{M}/hip/transcription_runtime.cpp@overlay/runtime.cpp@;s/PRIVATE src src\/include/PRIVATE overlay src src\/include/' CMakeLists.txt > lab/CMakeLists.txt
sed 's@-S \. -B build@-S lab -B lab/build@;s@--build build@--build lab/build@' build.sh | bash -eu
