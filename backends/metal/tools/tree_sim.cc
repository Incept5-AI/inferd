// tree_sim <codebooks> <a.cycles> [b.cycles ...]: offline token-tree study on the CPU (no GPU, no model).
//   The .cycles files come from spec_test with TREE_SIM=... TREE_SIM_DUMP=<prefix> (the drafter's per-position
//   candidates of every cycle of a chain run, plus the run's greedy output). For each tree shape it builds the
//   tree (src/core/tree.h) and walks it against the output, so it reports the tokens a tree verify would commit per cycle.
//   Env: SIM_BUDGETS (12,16), SIM_KIDS (4), SIM_TEMPS (1,1.5,2), SIM_DEPTHS (15).
// Build: clang++ -std=c++20 -O2 tools/tree_sim.cc -o build/tree_sim
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>
#include "../src/core/config.h"
#include "../src/core/tree.h"
#include "../src/core/copydraft.h"

struct Cyc { int b, pos0, staged, commit; std::vector<int> cand; std::vector<float> unary; std::vector<uint16_t> hp; };
struct Run { std::string name; int block; std::vector<Cyc> cyc; std::vector<std::vector<int>> toks; };

static std::vector<float> list(KN env, const char* dflt) {
  std::vector<float> v;
  for (const char* s = knob::raw(env) ? knob::raw(env) : dflt; *s;) {
    v.push_back(atof(s));
    while (*s && *s != ',') s++;
    if (*s) s++;
  }
  return v;
}

// Copy-draft study (lane gap-spec, 12 Dec 2026): context-copy chains (src/core/copydraft.h, n-gram 3) beside the drafter,
// inside one block of `rows` verify rows (root + rows - 1 drafts). For every recorded cycle it compares
//   chain        the drafter's chain (a tree with one child per node);
//   copy|chain   the copy chain instead of the drafter's when one exists with match >= M (host-only: still one chain);
//   copy|agree   the copy chain when its first token is the drafter's first token (the MTP path's rule), else the chain;
//   oracle       the better of the two chains per cycle (an upper bound for any chooser);
//   tree         best-first tree of `rows` nodes (kids k, temp t);
//   tree+copy    the tree shrunk until the copy chain's new nodes fit, the copy chain merged in (match >= M): a node on
//                the copy path that is already a tree node is shared. Accepted = the longest root path the truth follows.
static int prefix_ok(const int* a, int n, const int* truth, int nt) {
  int k = 0;
  while (k < n && k < nt && a[k] == truth[k]) k++;
  return k;
}
static int tree_has_prefix(const Tree& t, const int* p, int n) {  // how many of p's tokens are a root path of t
  int cur = 0, k = 0;
  while (k < n) {
    int nx = -1;
    for (int i = cur + 1; i < t.n; i++)
      if (t.par[i] == cur && t.tok[i] == p[k]) { nx = i; break; }
    if (nx < 0) break;
    cur = nx;
    k++;
  }
  return k;
}
static void copy_study(const std::vector<Run>& runs, const std::vector<uint16_t>& pred, const std::vector<uint16_t>& succ) {
  for (int rows : {8, 16}) {
    printf("\ncopy study, %d verify rows (root + %d drafts), n-gram 3:\n", rows, rows - 1);
    struct Arm { std::string name; double sum = 0; int hist[kMaxTree + 2] = {}; double bs[64] = {}; int bn[64] = {}; };
    std::vector<Arm> arms;
    auto arm = [&](const std::string& n) -> Arm& {
      for (auto& a : arms) if (a.name == n) return a;
      arms.push_back({n});
      return arms.back();
    };
    long ncyc = 0, nprop = 0;
    for (auto& r : runs) {
      std::vector<CopyIndex> idx(r.toks.size());
      for (auto& c : r.cyc) {
        const auto& tk = r.toks[c.b];
        const int e = c.pos0, nt = std::max(0, std::min((int)tk.size() - e - 1, kMaxTree));
        if (e >= (int)tk.size() || tk[e] != c.staged) continue;
        const int* truth = tk.data() + e + 1;
        ncyc++;
        DraftOut o{c.cand.data(), c.unary.data(), c.hp.data(), pred.data(), succ.data(), 0, r.block};
        TreeParams cp;
        cp.budget = std::min(rows, r.block);
        cp.max_kids = 1; cp.temp = 1;
        Tree ch;
        build_tree(o, c.staged, cp, ch);
        int chain[kMaxTree], nch = 0, path[kMaxTree + 1];
        for (int i = 1; i < ch.n; i++) chain[nch++] = ch.tok[i];
        const int a_chain = prefix_ok(chain, nch, truth, nt);
        std::vector<int> cpy;
        int match = 0;
        idx[c.b].propose(tk, e, rows - 1, cpy, match);
        nprop += !cpy.empty();
        const int a_copy = cpy.empty() ? -1 : prefix_ok(cpy.data(), (int)cpy.size(), truth, nt);
        auto add = [&](const std::string& n, int a) { Arm& x = arm(n); x.sum += a + 1; x.hist[std::min(a + 1, kMaxTree + 1)]++; if (c.b < 64) x.bs[c.b] += a + 1, x.bn[c.b]++; };
        add("chain", a_chain);
        add("oracle(chain,copy)", std::max(a_chain, a_copy));
        for (int M : {3, 4, 6, 8, 16})
          add("copy|chain M>=" + std::to_string(M), a_copy >= 0 && match >= M ? a_copy : a_chain);
        add("copy|agree", a_copy >= 0 && nch && cpy[0] == chain[0] ? a_copy : a_chain);
        for (int kk : {2, 3, 4})
          for (float temp : {1.0f, 1.5f}) {
            char nm[64];
            TreeParams tp;
            tp.max_kids = kk; tp.temp = temp; tp.budget = rows;
            Tree t;
            build_tree(o, c.staged, tp, t);
            const int a_tree = tree_walk_truth(t, truth, nt, path);
            snprintf(nm, sizeof nm, "tree k%d t%.1f", kk, temp);
            add(nm, a_tree);
            for (int M : {3, 6}) {
              int a = a_tree;
              if (a_copy >= 0 && match >= M) {
                int b = rows;
                for (; b >= 1; b--) {  // the largest tree whose union with the copy path fits in `rows` nodes
                  tp.budget = b;
                  build_tree(o, c.staged, tp, t);
                  if (b + (int)cpy.size() - tree_has_prefix(t, cpy.data(), (int)cpy.size()) <= rows) break;
                }
                const int n_cp = std::min((int)cpy.size(), rows - 1);
                a = std::max(b >= 1 ? tree_walk_truth(t, truth, nt, path) : 0, prefix_ok(cpy.data(), n_cp, truth, nt));
              }
              snprintf(nm, sizeof nm, "tree k%d t%.1f +copy M>=%d", kk, temp, M);
              add(nm, a);
            }
          }
      }
    }
    printf("  %ld cycles, a copy chain proposed in %ld (%.1f%%)\n", ncyc, nprop, 100.0 * nprop / std::max(1L, ncyc));
    for (auto& a : arms) {
      printf("  %-28s commit %.3f per cycle  hist", a.name.c_str(), a.sum / std::max(1L, ncyc));
      for (int i = 1; i <= kMaxTree + 1; i++) if (a.hist[i]) printf(" %d:%d", i, a.hist[i]);
      printf("\n");
    }
    printf("  by sequence (commit per cycle):\n");
    for (auto& a : arms) {
      printf("    %-28s", a.name.c_str());
      for (int b = 0; b < 64; b++) if (a.bn[b]) printf(" %d:%.2f", b, a.bs[b] / a.bn[b]);
      printf("\n");
    }
  }
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: tree_sim <codebooks> <cycles...>\n"); return 1; }
  FILE* f = fopen(argv[1], "rb");
  int64_t sz;
  fread(&sz, 8, 1, f);
  std::vector<uint16_t> pred(sz / 2), succ(sz / 2);
  fread(pred.data(), 1, sz, f);
  fread(succ.data(), 1, sz, f);
  fclose(f);
  std::vector<Run> runs;
  for (int a = 2; a < argc; a++) {
    Run r;
    r.name = argv[a];
    FILE* g = fopen(argv[a], "rb");
    int hdr[3];
    fread(hdr, 4, 3, g);
    r.block = hdr[1];
    for (int i = 0; i < hdr[0]; i++) {
      Cyc c;
      int h[4];
      fread(h, 4, 4, g);
      c.b = h[0]; c.pos0 = h[1]; c.staged = h[2]; c.commit = h[3];
      c.cand.resize(r.block * 16); c.unary.resize(r.block * 16); c.hp.resize(r.block * 256);
      fread(c.cand.data(), 4, c.cand.size(), g);
      fread(c.unary.data(), 4, c.unary.size(), g);
      fread(c.hp.data(), 2, c.hp.size(), g);
      r.cyc.push_back(std::move(c));
    }
    for (int s = 0; s < hdr[2]; s++) {
      int n;
      fread(&n, 4, 1, g);
      std::vector<int> t(n);
      fread(t.data(), 4, n, g);
      r.toks.push_back(t);
    }
    fclose(g);
    double ch = 0;
    for (auto& c : r.cyc) ch += c.commit;
    printf("%s: %zu cycles, chain commit %.3f\n", argv[a], r.cyc.size(), ch / r.cyc.size());
    runs.push_back(std::move(r));
  }
  for (float bud : list(KN::SIM_BUDGETS, "12,16"))
    for (float kk : list(KN::SIM_KIDS, "4"))
      for (float dep : list(KN::SIM_DEPTHS, "15"))
        for (float temp : list(KN::SIM_TEMPS, "1,1.5,2"))
        for (float dec : list(KN::SIM_DECAYS, "0"))
        for (float sl : list(KN::SIM_SLOPES, "0")) {
          TreeParams tp;
          tp.decay = dec;
          tp.slope = sl;
          tp.budget = (int)bud; tp.max_kids = (int)kk; tp.max_depth = (int)dep; tp.temp = temp;
          printf("budget %2d kids %d depth %2d temp %.2f decay %.2f slope %.2f:", tp.budget, tp.max_kids, tp.max_depth, tp.temp,
                 tp.decay, tp.slope);
          double gm = 1;
          for (auto& r : runs) {
            double sum = 0;
            for (auto& c : r.cyc) {
              DraftOut o{c.cand.data(), c.unary.data(), c.hp.data(), pred.data(), succ.data(), 0, r.block};
              Tree t;
              build_tree(o, c.staged, tp, t);
              const auto& tk = r.toks[c.b];
              int nt = std::max(0, std::min((int)tk.size() - c.pos0 - 1, kMaxTree));
              int path[kMaxTree + 1];
              sum += tree_walk_truth(t, tk.data() + c.pos0 + 1, nt, path) + 1;
            }
            const double m = sum / r.cyc.size();
            gm *= m;
            printf(" %.3f", m);
          }
          printf("  | geomean %.3f\n", std::pow(gm, 1.0 / runs.size()));
        }
  copy_study(runs, pred, succ);
}
