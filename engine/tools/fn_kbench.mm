// fn_kbench <case,...> [layers=4] [reps=96]
//   Flash-Next decode kernels (B = 1) on random weights of the oQ4e shapes, for comparing kernel variants on any NAX
//   Mac without the checkpoint: H 2560, 512 experts (I 640, top-10 + shared), hc 4, hc_low 320.
//   `layers` weight copies are cycled (more than the SLC holds) and `reps` launches go into one command buffer on the
//   serial encoder (the dispatch boundaries of a real step). Cases:
//     router16 | gu2f<R> (R = 1, 2, 4) | gu2fx<R> (the variant under test) | dn2 | dn2r<R> | dn2x | hcnd | hcum
//     moe      (router16 + gu2f2 + dn2 in a chain, as a layer's MoE)
//     moex     (router16 + gu2fx2 + dn2x)
//     hc       (hcnd + hcum)
//   Prints us per launch (per chain for moe / hc) and GB/s of the weights read.
#include <chrono>
#include <functional>
#include <random>
#include <sstream>
#include "../src/backend/metal/gpu.h"

static uint64_t rs = 88172645463325252ull;
static inline uint64_t xs() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return rs; }
static void fill_u32(BufRef b) { uint64_t* p = b.ptr<uint64_t>(); for (size_t i = 0; i < b.buf.length / 8; i++) p[i] = xs(); }
// wide-range bf16 (random sign, exponent 2^-12 .. 2^12, random mantissa): float sums over these are order-sensitive
static void fill_wide(BufRef b, int e0 = 115, int ne = 25) {
  uint16_t* p = b.ptr<uint16_t>();
  for (size_t i = 0; i < b.buf.length / 2; i++) { uint64_t r = xs(); p[i] = (uint16_t)(((r & 1) << 15) | ((e0 + (r >> 1) % ne) << 7) | ((r >> 8) & 127)); }
}
static void fill_bf16(BufRef b, uint16_t base, int spread) {
  uint16_t* p = b.ptr<uint16_t>(); for (size_t i = 0; i < b.buf.length / 2; i++) p[i] = base - (uint16_t)(xs() % spread);
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "fn_kbench");
  setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 2) { fprintf(stderr, "usage: fn_kbench <case,...> [layers] [reps]\n"); return 1; }
  @autoreleasepool {
    Gpu g("build/core.metallib");
    const int NL = argc > 2 ? atoi(argv[2]) : 4, reps = argc > 3 ? atoi(argv[3]) : 96;
    const int H = 2560, E = 512, I = 640, k = 10, HC = 4, HL = 320, NR = HL + HC, K4 = HC * H;
    struct Lw { BufRef egu, egs, egb, edn, eds, edb, sgu, sgs, sgb, sdn, sds, sdb, rt, rlog, hdn, hds, hdb, hup, hus, hub, hnw; };
    std::vector<Lw> L(NL);
    auto A = [&](size_t n) { return BufRef(g.alloc(n)); };
    for (auto& l : L) {
      l.egu = A((size_t)E * 2 * I * H / 2); l.egs = A((size_t)E * 2 * I * (H / 64) * 2); l.egb = A(l.egs.buf.length);
      l.edn = A((size_t)E * H * I / 2); l.eds = A((size_t)E * H * (I / 64) * 2); l.edb = A(l.eds.buf.length);
      l.sgu = A((size_t)2 * I * H); l.sgs = A((size_t)2 * I * (H / 64) * 2); l.sgb = A(l.sgs.buf.length);
      l.sdn = A((size_t)H * I); l.sds = A((size_t)H * (I / 64) * 2); l.sdb = A(l.sds.buf.length);
      l.rt = A((size_t)(E + 1) * H * 2); l.rlog = A((size_t)(E + 1) * 4 * 8);
      l.hdn = A((size_t)NR * K4); l.hds = A((size_t)NR * (K4 / 64) * 2); l.hdb = A(l.hds.buf.length);
      l.hup = A((size_t)K4 * HL); l.hus = A((size_t)K4 * (HL / 64) * 2); l.hub = A(l.hus.buf.length);
      l.hnw = A((size_t)HC * H * 2);
      for (BufRef b : {l.egu, l.edn, l.sgu, l.sdn, l.hdn, l.hup}) fill_u32(b);
      for (BufRef b : {l.egs, l.eds, l.sgs, l.sds, l.hds, l.hus}) fill_bf16(b, 0x3c00, 255);   // ~ +0.008
      for (BufRef b : {l.egb, l.edb, l.sgb, l.sdb, l.hdb, l.hub}) fill_bf16(b, 0xbc00, 255);   // ~ -0.008
      fill_bf16(l.rt, 0x3c00, 255); fill_bf16(l.hnw, 0x3c00, 255);
      float* rl = l.rlog.ptr<float>(); for (int i = 0; i <= E; i++) rl[i] = (float)(xs() % 10000) / 1000.f;
    }
    // routers are small (2.6 MB): 64 copies so a run of them is not served from the SLC
    std::vector<BufRef> RT;
    for (int i = 0; i < 64; i++) { RT.push_back(A((size_t)(E + 1) * H * 2)); fill_bf16(RT.back(), 0x3c00, 255); }
    int rti = 0;
    BufRef x = A((size_t)H * 2 * 8), xn = A((size_t)K4 * 2 * 8), act = A((size_t)(k + 1) * I * 2 * 8), out = A((size_t)H * 2 * 8);
    BufRef hx = A((size_t)K4 * 2 * 8), parts = A((size_t)HC * NR * 4 * 8), injw = A(64 * 4), injw2 = A(64 * 4), rlog = A((size_t)(E + 1) * 4 * 8);
    BufRef plan = A((size_t)(1 + 8 * 16 * 9) * 4);
    BufRef ridx = A(64 * 4), rw = A(64 * 4), rsg = A(64 * 4), hn = A((size_t)K4 * 2 * 8);
    fill_bf16(x, 0x3f80, 127); fill_bf16(hx, 0x3f80, 127);
    if (getenv("KB_WIDE")) { fill_wide(x, 110, 16); fill_wide(hx); fill_wide(out); }
    for (int i = 0; i < 16; i++) injw.ptr<float>()[i] = injw2.ptr<float>()[i] = 1.f;
    for (int i = 0; i < k; i++) { ridx.ptr<int>()[i] = (int)(xs() % E); rw.ptr<float>()[i] = 0.1f; }
    rsg.ptr<float>()[0] = 0.5f;

    // 4-bit routed rows: 32 bytes + bf16 scale and bias per 64 weights (x 1.125); the shared expert 8-bit (x 1.0625)
    const double gu_b = (double)k * I * H * 1.125 + 2.0 * I * H * 1.0625, dn_b = (double)k * H * I / 2 * 1.125 + (double)H * I * 1.0625;
    const double hd_b = (double)NR * K4 * 1.0625, hu_b = (double)K4 * HL * 1.0625, rt_b = (double)(E + 1) * H * 2;

    const char* rname = getenv("KB_ROUTER") ? getenv("KB_ROUTER") : "moe_router16";
    auto router = [&](Enc& e, Lw& l) {
      struct { int N, K, T; } r1{E + 1, H, 1};
      e.k(rname).buf(0, x).buf(1, RT[rti++ % 64]).buf(2, l.rlog).args(3, r1);
      e.groups(S3((E + 1 + 3) / 4), S3(256));
    };
    auto gu2f = [&](Enc& e, Lw& l, const std::string& kn, int rps) {
      struct { int k, I, K, xr, T, E, stride; } fa{k, I, H, 0x80, 1, E, E + 1};
      e.k(kn.c_str()).buf(0, x).buf(1, l.rlog).buf(2, l.egu).buf(3, l.egs).buf(4, l.egb).buf(5, l.sgu).buf(6, l.sgs)
          .buf(7, l.sgb).buf(8, act).args(9, fa).buf(10, ridx).buf(11, rw).buf(12, rsg);
      e.groups(S3(I / (8 * rps), k + 1), S3(256));
    };
    auto dn = [&](Enc& e, Lw& l, const std::string& kn, int rps) {
      struct { int k, I, H, xr, assign; } da{k, I, H, 0x80, 1};
      e.k(kn.c_str()).buf(0, act).buf(1, ridx).buf(2, rw).buf(3, rsg).buf(4, l.edn).buf(5, l.eds).buf(6, l.edb)
          .buf(7, l.sdn).buf(8, l.sds).buf(9, l.sdb).buf(10, out).args(11, da);
      e.groups(S3(H / (8 * rps), 1), S3(256));
    };
    bool xr0 = false;
    auto hcnd = [&](Enc& e, Lw& l, const char* kn, int rps) {
      struct { int H, hc, NR, pend, xr; float eps; } na{H, HC, NR, 1, xr0 ? 0 : strstr(kn, "4") ? 8 : 0x80, 1e-6f};
      e.k(kn).buf(0, hx).buf(1, out).buf(2, injw).buf(3, l.hnw).buf(4, l.hdn).buf(5, l.hds).buf(6, l.hdb).buf(7, hn)
          .buf(8, parts).args(9, na);
      e.groups(S3((NR + 8 * rps - 1) / (8 * rps), HC, 1), S3(256));
    };
    auto hcum = [&](Enc& e, Lw& l, const char* kn, int rps) {
      struct { int H, hc, R, NR, pend, inject, xr; } ua{H, HC, HL, NR, 1, 1, xr0 ? 0 : strstr(kn, "4") ? 8 : 0x80};
      e.k(kn).buf(0, parts).buf(1, l.hup).buf(2, l.hus).buf(3, l.hub).buf(4, hn).buf(5, xn).buf(6, injw2).buf(7, hx)
          .buf(8, out).buf(9, injw).args(10, ua);
      e.groups(S3((H + 8 * rps - 1) / (8 * rps), 1), S3(256));
    };

    // KB_LIB_A=<metallib>: cmp:A:B runs A from that library (e.g. a build of the previous commit), B from build/
    Gpu* gb = getenv("KB_LIB_A") ? new Gpu(getenv("KB_LIB_A")) : nullptr;
    std::stringstream cs(argv[1]);
    for (std::string c; std::getline(cs, c, ',');) {
      double bytes = 0;
      std::function<void(Enc&, Lw&)> f;
      auto rp = [&](const std::string& pre) { return c.size() > pre.size() ? atoi(c.c_str() + pre.size()) : 1; };
      if (c == "router16") { f = router; bytes = rt_b; }
      else if (c.rfind("gu2fx", 0) == 0) { int r = rp("gu2fx"); f = [&, r](Enc& e, Lw& l) { gu2f(e, l, "moe_gu2fx_4_8_r" + std::to_string(r), r); }; bytes = gu_b; }
      else if (c.rfind("gu2f", 0) == 0) { int r = rp("gu2f"); f = [&, r](Enc& e, Lw& l) { gu2f(e, l, "moe_gu2f_4_8_r" + std::to_string(r), r); }; bytes = gu_b; }
      else if (c == "dn2") { f = [&](Enc& e, Lw& l) { dn(e, l, "moe_dn2_4_8", 1); }; bytes = dn_b; }
      else if (c.rfind("dn2b", 0) == 0) { const int hb = atoi(c.c_str() + 4); f = [&, hb](Enc& e, Lw& l) {
          dn(e, l, "moe_dn2b_4_8_h" + std::to_string(hb), hb / 8); }; bytes = dn_b; }
      else if (c.rfind("dn2r", 0) == 0) { int r = rp("dn2r"); f = [&, r](Enc& e, Lw& l) { dn(e, l, "moe_dn2r_4_8_r" + std::to_string(r), r); }; bytes = dn_b; }
      else if (c == "hcnd") { f = [&](Enc& e, Lw& l) { hcnd(e, l, "hc_nd8", 1); }; bytes = hd_b; }
      else if (c == "hcum") { f = [&](Enc& e, Lw& l) { hcum(e, l, "hc_um8", 1); }; bytes = hu_b; }
      else if (c == "plan4" || c == "plan1") {  // moe_plan (T rows: the verify path's routing) on the layer's router logits
        const int T = c == "plan4" ? 4 : 1;
        f = [&, T](Enc& e, Lw& l) { struct { int E, k, stride, T, dedup; } pa{E, k, E + 1, T, 1};
          e.k("moe_plan").buf(0, l.rlog).buf(1, ridx).buf(2, rw).buf(3, rsg).buf(4, plan).args(5, pa); e.groups(S3(1), S3(256)); };
        bytes = 0; }
      else if (c.rfind("qmvs", 0) == 0) {  // qmvs on one native segment of 4/5/6/8 bits, N 16,384 x K 2,560 (an in_proj)
        const int bits = atoi(c.c_str() + 4), QN = 16384, QK = 2560, NQ = 8;
        static std::vector<BufRef> QW, QS, QB, QST, QBT; static BufRef seg, xq, yq; static int qb = 0;
        if (qb != bits) {
          QW.clear(); QS.clear(); QB.clear(); QST.clear(); QBT.clear();
          // tile-major copies ([N/8][kg][8], IDEAS #65) for the qmvst / qmvsth kernels
          auto tm = [&](BufRef src) { const int kg = QK / 64; BufRef d = A(src.buf.length); const uint16_t* a = src.ptr<uint16_t>();
            uint16_t* o = d.ptr<uint16_t>(); for (int n = 0; n < QN; n++) for (int gi = 0; gi < kg; gi++)
              o[((size_t)(n / 8) * kg + gi) * 8 + n % 8] = a[(size_t)n * kg + gi]; return d; };
          for (int i = 0; i < NQ; i++) {
            QW.push_back(A((size_t)QN * QK * bits / 8)); fill_u32(QW.back());
            QS.push_back(A((size_t)QN * (QK / 64) * 2)); fill_bf16(QS.back(), 0x3c00, 255);
            QB.push_back(A((size_t)QN * (QK / 64) * 2)); fill_bf16(QB.back(), 0xbc00, 255);
            if (getenv("KB_WIDE")) { fill_wide(QS.back(), 110, 16); fill_wide(QB.back(), 110, 16); }
            QST.push_back(tm(QS.back())); QBT.push_back(tm(QB.back()));
          }
          seg = A(16); int* sp = seg.ptr<int>(); sp[0] = QN; sp[1] = bits; sp[2] = 0; sp[3] = 0;
          xq = A((size_t)QK * 2 * 8); yq = A((size_t)QN * 4 * 8); qb = bits;
          if (getenv("KB_WIDE")) fill_wide(xq, 110, 16); else fill_bf16(xq, 0x3f80, 127);
        }
        static int qi = 0;
        static const char* qname = nullptr;  // KB_QCMP: KB_QMVS_A for the first run (its grid from KB_RA)
        static const int QM = getenv("KB_M") ? atoi(getenv("KB_M")) : 1;
        f = [&](Enc& e, Lw& l) { struct { int M, N, K, xr; } an{QM, QN, QK, 0}; struct { int n; } sa{1};
          const char* qn = qname ? qname : getenv("KB_QMVS") ? getenv("KB_QMVS") : "qmvs_r1_m0";
          const int QR = atoi(strstr(qn, "_r") + 2);
          const bool st = strstr(qn, "qmvst") != nullptr;
          e.k(qn).buf(0, xq).buf(1, QW[qi % NQ]).buf(2, st ? QST[qi % NQ] : QS[qi % NQ]).buf(3, st ? QBT[qi % NQ] : QB[qi % NQ]).buf(4, yq).args(5, an)
              .buf(6, seg).args(7, sa); qi++;
          e.groups(S3((QM + QR - 1) / QR, QN / 8), S3(64)); };
        bytes = (double)QN * QK * bits / 8 + (double)QN * QK / 64 * 4;
        if (getenv("KB_QCMP")) {  // run once on weight copy 0 with library A and with build/, compare y
          auto run1 = [&](Gpu& gg) { memset(yq.buf.contents, 0, yq.buf.length); id<MTLCommandBuffer> cb = [gg.queue commandBuffer]; Enc e(gg, cb);
            qi = 0; f(e, L[0]); e.end(); [cb commit]; [cb waitUntilCompleted];
            return std::vector<uint8_t>((uint8_t*)yq.buf.contents, (uint8_t*)yq.buf.contents + yq.buf.length); };
          qname = getenv("KB_QMVS_A"); auto ya = run1(gb ? *gb : g); qname = nullptr; auto yb = run1(g);
          printf("%s: %s\n", c.c_str(), ya == yb ? "identical bytes" : "DIFFERS");
          continue;
        }
      }
      else if (c == "nop") { f = [&](Enc& e, Lw& l) { struct { int H, hc; } ma{32, HC};
          e.k("hc_inject").buf(0, hx).buf(1, out).buf(2, injw).args(3, ma); e.threads(S3(32, 1), S3(32)); }; bytes = 0; }
      else if (c == "hcnd4") { f = [&](Enc& e, Lw& l) { hcnd(e, l, "hc_nd4", 1); }; bytes = hd_b * 1.125 / 2 / 1.0625; }
      else if (c == "hcum4") { f = [&](Enc& e, Lw& l) { hcum(e, l, "hc_um4", 1); }; bytes = hu_b * 1.125 / 2 / 1.0625; }
      else if (c == "hc4r2" || c == "hc4r4") { const int r = c.back() - '0'; f = [&, r](Enc& e, Lw& l) {
          hcnd(e, l, r == 2 ? "hc_nd4_r2" : "hc_nd4_r4", r); hcum(e, l, r == 2 ? "hc_um4_r2" : "hc_um4_r4", r); }; bytes = (hd_b + hu_b) * 1.125 / 2 / 1.0625; }
      else if (c == "hc4") { f = [&](Enc& e, Lw& l) { hcnd(e, l, "hc_nd4", 1); hcum(e, l, "hc_um4", 1); }; bytes = (hd_b + hu_b) * 1.125 / 2 / 1.0625; }
      else if (c == "hcndx") { f = [&](Enc& e, Lw& l) { hcnd(e, l, "hc_ndx8", 1); }; bytes = hd_b; }
      else if (c == "hcumx") { f = [&](Enc& e, Lw& l) { hcum(e, l, "hc_umx8", 1); }; bytes = hu_b; }
      else if (c == "moe") { f = [&](Enc& e, Lw& l) { router(e, l); gu2f(e, l, "moe_gu2f_4_8_r2", 2); dn(e, l, "moe_dn2_4_8", 1); }; bytes = rt_b + gu_b + dn_b; }
      else if (c == "moex") { f = [&](Enc& e, Lw& l) { router(e, l); gu2f(e, l, "moe_gu2fx_4_8_r2", 2); dn(e, l, "moe_dn2x_4_8", 1); }; bytes = rt_b + gu_b + dn_b; }
      else if (c == "hc") { f = [&](Enc& e, Lw& l) { hcnd(e, l, "hc_nd8", 1); hcum(e, l, "hc_um8", 1); }; bytes = hd_b + hu_b; }
      else if (c == "hcx") { f = [&](Enc& e, Lw& l) { hcnd(e, l, "hc_ndx8", 1); hcum(e, l, "hc_umx8", 1); }; bytes = hd_b + hu_b; }
      else if (c == "cmphc4") {  // hc_nd4 + hc_um4 on 4-bit rows vs hc_nd8 + hc_um8 (KB_LIB_A if set) on the rows widened
        xr0 = true;
        int bad = 0;
        for (int li = 0; li < NL; li++) {
          Lw w8 = L[li];
          w8.hdn = A((size_t)NR * K4); w8.hup = A((size_t)K4 * HL);
          auto widen = [](BufRef src, BufRef dst, size_t n) {
            const uint8_t* a = src.ptr<uint8_t>(); uint8_t* b = dst.ptr<uint8_t>();
            for (size_t i = 0; i < n; i++) b[i] = (a[i / 2] >> (4 * (i & 1))) & 15;
          };
          widen(L[li].hdn, w8.hdn, (size_t)NR * K4); widen(L[li].hup, w8.hup, (size_t)K4 * HL);
          std::vector<uint8_t> hx0((uint8_t*)hx.buf.contents, (uint8_t*)hx.buf.contents + hx.buf.length);
          std::vector<BufRef> outs{hn, parts, xn, hx, injw2};
          auto run2 = [&](Gpu& gg, Lw& l, const char* a, const char* b) {
            for (BufRef o : outs) memset(o.buf.contents, 0, o.buf.length);
            memcpy(hx.buf.contents, hx0.data(), hx0.size());
            id<MTLCommandBuffer> cb = [gg.queue commandBuffer];
            Enc e(gg, cb);
            hcnd(e, l, a, 1); hcum(e, l, b, 1);
            e.end(); [cb commit]; [cb waitUntilCompleted];
            std::vector<std::vector<uint8_t>> r;
            for (BufRef o : outs) r.emplace_back((uint8_t*)o.buf.contents, (uint8_t*)o.buf.contents + o.buf.length);
            return r;
          };
          auto r8 = run2(gb ? *gb : g, w8, "hc_nd8", "hc_um8");
          auto r4 = run2(getenv("KB_OLD4") && gb ? *gb : g, L[li], "hc_nd4", "hc_um4");
          auto r8n = run2(g, w8, "hc_nd8", "hc_um8");
          for (size_t o = 0; o < outs.size(); o++) {
            if (r8[o] != r4[o]) { bad++; printf("  layer %d: output %zu 4-bit differs\n", li, o); }
            if (r8[o] != r8n[o]) { bad++; printf("  layer %d: output %zu 8-bit new lib differs\n", li, o); }
          }
          memcpy(hx.buf.contents, hx0.data(), hx0.size());
        }
        xr0 = false;
        printf("cmphc4: %s\n", bad ? "DIFFERS" : "identical bytes on every layer (4-bit vs widened, new vs A)");
        continue;
      }
      else if (c.rfind("cmp:", 0) == 0) {  // cmp:A:B
        const size_t c1 = c.find(':', 4);
        const std::string ka = c.substr(4, c1 - 4), kb = c.substr(c1 + 1);  // run A and B on every layer, compare outputs
        auto one = [&](const std::string& kn, Lw& l, Gpu& gg) {
          id<MTLCommandBuffer> cb = [gg.queue commandBuffer];
          Enc e(gg, cb);
          if (!getenv("KB_RLOG")) router(e, l);  // KB_RLOG=sigma: router logits ~N(0, sigma) filled on the host
          if (kn.find("gu2") != std::string::npos) gu2f(e, l, kn, kn.back() - '0');
          else if (kn.find("dn2") != std::string::npos) {  // real activations and picks first (the production gate/up)
            gu2f(e, l, "moe_gu2f_4_8_r2", 2);
            const size_t hp = kn.find("_h");
            dn(e, l, kn, hp == std::string::npos ? 1 : atoi(kn.c_str() + hp + 2) / 8);
          }
          else if (kn.find("hc_nd") != std::string::npos) hcnd(e, l, kn.c_str(), 1);
          else hcum(e, l, kn.c_str(), 1);
          e.end(); [cb commit]; [cb waitUntilCompleted];
        };
        std::vector<BufRef> outs{act, ridx, rw, rsg, out, hn, parts, xn, hx, injw2};
        if (ka.find("dn2") != std::string::npos) outs = {out};  // act etc. are the shared gate/up's
        int bad = 0;
        for (int li = 0; li < NL; li++) {
          if (getenv("KB_WIDE")) fill_wide(x, 110, 16); else fill_bf16(x, 0x3f80, 127);
          if (const char* rs_ = getenv("KB_RLOG")) {
            std::mt19937 gen(li * 7 + 1); std::normal_distribution<float> nd(0.f, atof(rs_));
            float* rl = L[li].rlog.ptr<float>(); for (int i = 0; i <= E; i++) rl[i] = nd(gen);
          }
          for (int t = 0; t < 2; t++) {  // the same inputs for both (reset the in-place buffers)
            uint64_t seed = rs; (void)seed;
          }
          std::vector<std::vector<uint8_t>> ra, rb;
          std::vector<uint8_t> hx0((uint8_t*)hx.buf.contents, (uint8_t*)hx.buf.contents + hx.buf.length);
          for (BufRef b : outs) memset(b.buf.contents, 0, b.buf.length);
          memcpy(hx.buf.contents, hx0.data(), hx0.size());
          for (int i = 0; i < 16; i++) injw.ptr<float>()[i] = 1.f;
          rti = li; one(ka, L[li], gb ? *gb : g);
          for (BufRef b : outs) ra.emplace_back((uint8_t*)b.buf.contents, (uint8_t*)b.buf.contents + b.buf.length);
          for (BufRef b : outs) memset(b.buf.contents, 0, b.buf.length);
          memcpy(hx.buf.contents, hx0.data(), hx0.size());
          rti = li; one(kb, L[li], g);
          for (size_t o = 0; o < outs.size(); o++)
            if (memcmp(ra[o].data(), outs[o].buf.contents, ra[o].size())) { bad++; printf("  layer %d: output %zu differs\n", li, o); }
        }
        printf("%s: %s\n", c.c_str(), bad ? "DIFFERS" : "identical bytes on every layer");
        continue;
      }
      else { printf("%s: unknown case\n", c.c_str()); continue; }
      std::vector<double> ts;
      for (int it = 0; it < 9; it++) {
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        // KB_CONC=1: concurrent encoder with a barrier after every dispatch (Enc's conc mode); 2: no barriers at all
        static const int conc = getenv("KB_CONC") ? atoi(getenv("KB_CONC")) : 0;
        Enc e(g, cb, conc > 0);
        if (conc == 2) e.autobar = false;
        for (int r = 0; r < reps; r++) {
          // the step's experts differ per layer: router logits from the layer's own table
          f(e, L[r % NL]);
        }
        e.end();
        [cb commit];
        [cb waitUntilCompleted];
        if (it >= 2) ts.push_back((cb.GPUEndTime - cb.GPUStartTime) / reps);
      }
      std::sort(ts.begin(), ts.end());
      const double s = ts[ts.size() / 2];
      printf("%-10s %7.1f us  %6.0f GB/s  (min %.1f max %.1f)\n", c.c_str(), s * 1e6, bytes / s / 1e9, ts.front() * 1e6, ts.back() * 1e6);
    }
  }
  return 0;
}
