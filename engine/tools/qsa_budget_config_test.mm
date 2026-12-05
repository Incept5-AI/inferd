// Test QSA configuration parsing and KV layout without model weights or a GPU.
#include <cstdlib>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

#include "models/qwen35/config.h"

int main() {
  const std::string body = R"({
    "model_type":"qwen4_exp_text","hidden_size":3072,"intermediate_size":8192,
    "num_hidden_layers":4,"vocab_size":248320,"full_attention_interval":4,
    "num_attention_heads":24,"num_key_value_heads":2,"head_dim":256,
    "rms_norm_eps":0.00001,"hc_count":4,"hc_lowrank":256,"mtp_num_hidden_layers":1,
    "linear_num_key_heads":4,"linear_num_value_heads":8,"linear_key_head_dim":128,
    "linear_value_head_dim":128,"linear_conv_kernel_dim":4,
    "indexer_budget":2048,"indexer_compress_ratio":4,
    "indexer_n_heads":4,"indexer_kv_heads":1,"indexer_head_dim":128
  })";
  const auto flash = json::parse(body);
  auto dense = flash;
  dense.o["model_type"].s = "qwen3_5";
  auto alternate = flash;
  alternate.o["indexer_compress_ratio"] = json::parse("2");

  unsetenv("QSA_INDEXER_BUDGET");
  unsetenv("QSA_DENSE");
  unsetenv("QSA");
  setenv("MTP", "1", 1);
  const Qwen35Config baseline(flash);
  if (!baseline.qsa || baseline.qsa_topk != 512 || baseline.mtp != 1) return 2;
  const auto bytes = baseline.kv_block_bytes(true);
  for (auto [value, blocks] : {std::pair{"0", 512}, {"2048", 512}, {"4096", 1024}, {"8192", 2048}}) {
    setenv("QSA_INDEXER_BUDGET", value, 1);
    const Qwen35Config cfg(flash);
    if (cfg.qsa_topk != blocks || cfg.qsa_dense_end() != (blocks + 1) * 4 - 1 ||
        cfg.kv_block_bytes(true) != bytes || cfg.mtp != 1) return 3;
  }
  auto different_checkpoint = flash;
  different_checkpoint.o["indexer_budget"] = json::parse("6144");
  unsetenv("QSA_INDEXER_BUDGET");
  if (Qwen35Config(different_checkpoint).qsa_topk != 1536) return 6;
  setenv("QSA_INDEXER_BUDGET", "0", 1);
  if (Qwen35Config(different_checkpoint).qsa_topk != 1536) return 7;
  auto rejected = [&](const json::Value& config, const char* value, const char* qsa = "1",
                      const char* dense_mode = "0") {
    pid_t pid = fork();
    if (pid < 0) return false;
    if (pid == 0) {
      setenv("QSA_INDEXER_BUDGET", value, 1);
      setenv("QSA", qsa, 1);
      setenv("QSA_DENSE", dense_mode, 1);
      const Qwen35Config unexpected(config);
      _exit(0);
    }
    int status = 0;
    return waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 1;
  };
  for (const char* invalid : {"", "-1", "2049", "8191", "16384", "4096.0", "oops"})
    if (!rejected(flash, invalid)) return 4;
  if (!rejected(dense, "4096") || !rejected(alternate, "4096") ||
      !rejected(flash, "4096", "0") || !rejected(flash, "4096", "1", "1")) return 5;
  puts("QSA config tests passed");
}
