// Tensor name maps (refactor P17, loaders lane 28 Nov): a source checkpoint's tensor names -> the canonical names the
// model loaders ask for. Canonical = the MLX (mlx-community) spelling the loaders were written against, so an MLX
// checkpoint maps through `identity` and keeps every byte where it was.
// A map is a list of prefix rewrites, tried in order (first match wins), plus prefixes whose tensors are dropped (not
// served: e.g. a vision tower when only the text model loads). Value transforms that go with a source spelling
// (HF's zero-centred norms, conv1d axis order: mlx_lm's sanitize) are NOT here: they belong to the converter that
// declares which map it needs, so a renamed tensor is never served without its transform.
// Host-only: plain C++, no Metal.
#pragma once
#include <string>
#include <utility>
#include <vector>

namespace formats {

struct NameMap {
  std::string name = "identity";
  std::vector<std::pair<std::string, std::string>> prefix;  // {source prefix, canonical prefix}
  std::vector<std::string> drop;                             // source prefixes left out of the index

  bool identity() const { return prefix.empty() && drop.empty(); }
  bool dropped(const std::string& src) const {
    for (auto& d : drop)
      if (src.compare(0, d.size(), d) == 0) return true;
    return false;
  }
  // The canonical name of a source tensor (unchanged when no rule matches).
  std::string canonical(const std::string& src) const {
    for (auto& [from, to] : prefix)
      if (src.compare(0, from.size(), from) == 0) return to + src.substr(from.size());
    return src;
  }

  static NameMap mlx() { return NameMap{}; }
  // Hugging Face Qwen3.5 / 3.6 / 3.8 conditional-generation checkpoints (Qwen/Qwen3.8-27B): the text model under
  // model.language_model, the head at the root, the vision tower under model.visual (mlx_vlm's qwen3_5 sanitize
  // spelling: language_model.model.*, language_model.lm_head.*, vision_tower.*). mtp.* keeps its name.
  static NameMap hf_qwen35() {
    NameMap m;
    m.name = "hf-qwen3.5";
    m.prefix = {{"model.language_model.", "language_model.model."}, {"lm_head.", "language_model.lm_head."},
                {"model.visual.", "vision_tower."}};
    return m;
  }
};

}  // namespace formats
