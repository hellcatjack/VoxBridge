// Private local binary protocol. No listener or network port.
#include "src/models/qwen3_asr/hip/transcription_runtime.hpp"
#include <hip/hip_runtime.h>
#include <array>
#include <bit>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace gufo::models::qwen3_asr;
static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);

static void reply(std::string_view language, std::string_view text) {
  std::uint32_t lengths[]{static_cast<std::uint32_t>(language.size()),
                          static_cast<std::uint32_t>(text.size())};
  std::cout.write(reinterpret_cast<const char*>(lengths), sizeof lengths);
  std::cout << language << text << std::flush;
}

int main(int argc, char** argv) try {
  if (argc != 2) return 2;
  hipDeviceProp_t device{};
  if (hipGetDeviceProperties(&device, 0) != hipSuccess ||
      !std::string_view(device.gcnArchName).starts_with("gfx1151"))
    throw std::runtime_error("Expected gfx1151 HIP device");
  std::string error;
  auto runtime = hip::TranscriptionHipRuntime::Create(argv[1], 2048, &error, false);
  if (!runtime) throw std::runtime_error(error);
  reply("READY", device.gcnArchName);

  std::vector<std::uint32_t> tokens;
  std::uint32_t active = 0;
  std::array<std::uint32_t, 6> header{};
  while (std::cin.read(reinterpret_cast<char*>(header.data()), sizeof header)) {
    const auto [id, samples, lang_size, ctx_size, limit, rollback] = header;
    if (!samples || samples > 16000 * 180 || lang_size > 64 ||
        ctx_size > 8192 || !limit || limit > 1024)
      throw std::runtime_error("Invalid request size");
    std::string language(lang_size, '\0'), context(ctx_size, '\0');
    std::vector<float> audio(samples);
    std::cin.read(language.data(), lang_size);
    std::cin.read(context.data(), ctx_size);
    if (!std::cin.read(reinterpret_cast<char*>(audio.data()), samples * sizeof(float)))
      throw std::runtime_error("Short audio frame");
    TranscriptionRequest request;
    request.pcm16k = audio;
    if (!language.empty()) request.language = language;
    request.context = context;
    request.max_new_tokens = limit;
    TranscriptionResult result;
    if (id) {
      if (active != id) tokens.clear();
      active = id;
      result = runtime->Draft(request, tokens, rollback);
    } else if (!runtime->Transcribe(request, {}, &result, &error)) {
      throw std::runtime_error(error);
    }
    reply(result.language, result.text);
  }
  return 0;
} catch (const std::exception& e) {
  std::cerr << "Gufo HIP: " << e.what() << std::endl;
  reply("ERROR", e.what());
  return 1;
}
