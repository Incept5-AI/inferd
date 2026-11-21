// Engine-wide constants shared by the runtime (scheduler, spill, drafters) and every model (refactor P9).
// Plain C++: no Metal or backend headers (core/ builds without them).
#pragma once

// Tokens per KV block: the page of every paged cache, the trie's key unit and the spill tier's block.
constexpr int KV_BLOCK = 32;
// Largest speculative block (staged token + drafts); also the emit stride per sequence (spec.metal MAX_BLOCK).
// 16 since 2026-11-02 (DFlash2 at block 16 for one or a few streams).
constexpr int kMaxBlock = 16;
// Most nodes per token tree (the ancestor mask is a uint32; src/core/tree.h).
constexpr int kMaxTree = 32;
