// Model registry (refactor P10; 01-model-runtime.md §2.3): what the server knows of a checkpoint before loading it
// (layout_for: the KV pool is sized from the cache layout before any weight is read) and the factory that loads it
// behind the Model interface. Every family the main engine serves is a Qwen35 today (Qwen3.5/3.6/3.8, Qwen3,
// Flash-Next, Gemma-4, Glimmer, GLM-5.3); the branch engines (DeepSeek V4.1, GLM-5.3-Flash) join at P19-P20.
#pragma once
#include <memory>
#include <string>
#include "core/json.h"
#include "core/model.h"
#include "qwen35.h"

// The model family of a checkpoint config (ModelInfo::family).
inline std::string family_for(const json::Value& config) { return Qwen35Config(config).family(); }

// The cache layout the model will allocate, decided before loading: the KV8 / KV4 choice is the model's own (KV8
// knob: int8 values + a float scale; bf16 for Gemma-4 and GLM-5.3's latents; KV4 opt-in). Paged specs are final; the
// slot specs leave out what only the loaded weights decide (Flash-Next's PLE history), so size slots from the model.
inline core::CacheLayout layout_for(const json::Value& config) {
  const Qwen35Config cfg(config);
  const bool kv8 = cfg.kv8_wanted();
  const bool kv4 = cfg.kv4_wanted(kv8);
  return cfg.cache_layout(kv8, kv4);
}

// Load a checkpoint for steps of up to cap.max_tokens rows from cap.max_seqs sequences, cap.n_slots state slots and a
// pool of cap.n_blocks KV blocks (the server re-sizes it with alloc_kv once the rest is allocated).
inline std::unique_ptr<Model> make_model(Gpu& g, const Checkpoint& ck, const core::Capacity& cap) {
  return std::make_unique<Qwen35>(g, ck, cap.max_tokens, cap.max_seqs, cap.n_slots, cap.n_blocks, cap.max_blocks);
}
