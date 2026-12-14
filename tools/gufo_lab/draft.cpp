// Included in the experimental Gufo translation unit by the lab build.
namespace gufo::models::qwen3_asr::hip {
TranscriptionResult TranscriptionHipRuntime::Draft(
    const TranscriptionRequest& request, std::vector<std::uint32_t>& previous,
    std::size_t rollback) {
  auto language = NormalizeLanguage(request.language, impl_->config.supported_languages);
  std::vector<std::uint32_t> generated;
  std::string error;
  const auto ids = std::span<const std::uint32_t>(previous);
  auto fixed = ids.size() - std::min(rollback, ids.size());
  // Keep byte-split Unicode characters entirely in the revisable suffix.
  while (fixed) {
    const auto raw = impl_->DecodeTokensLocked(ids.first(fixed));
    if (core::Utf8Decoder{}.Push(raw) == raw) break;
    --fixed;
  }
  const auto decode = [&](std::size_t limit) {
    generated.clear();
    if (!impl_->RunLiveChunkPass(request.pcm16k, request.context, language,
                                 ids.subspan(fixed), limit, {},
                                 &generated, &error, ids.first(fixed)))
      throw std::runtime_error(error);
  };
  decode(request.max_new_tokens);
  // A dense chunk can exceed the streaming budget. Never return a truncated
  // hypothesis as a successful draft or retry indefinitely.
  if (!generated.empty() && !IsStopToken(generated.back()) && request.max_new_tokens < 128)
    decode(128);
  if (generated.empty() || !IsStopToken(generated.back()))
    throw std::runtime_error("Gufo draft did not finish within the token budget");
  generated.insert(generated.begin(), ids.begin(), ids.begin() + fixed);
  const auto parsed = ParseTranscription(impl_->DecodeTokensLocked(generated), language);
  generated.pop_back();
  previous = std::move(generated);
  TranscriptionResult result;
  result.text = core::Utf8Decoder{}.Push(parsed.text, true);
  result.language = parsed.language;
  return result;
}
}  // namespace gufo::models::qwen3_asr::hip
