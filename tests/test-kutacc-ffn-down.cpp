// Gate test for replacing one ffn_down matmul with the Kutacc int8 SME GEMM.
//
// The same activation matrix goes through two paths:
//   A) ggml Q8_0 x F32 mul_mat, the current llama.cpp prefill kernel
//   B) per-row int8 weight, per-row int8 activations, kutacc s8_s8_gemm_bf16_dq
//
// The weight is read from the real GGUF tensor, so the numeric comparison also
// covers Q8_0 block scales -> per-row int8 requantization.
//
// Kutacc is opened with dlopen and its C++ symbols are found by scanning the
// dynamic symbol table, because a link-time dependency is not allowed.

#if !defined(__linux__) || !defined(__aarch64__)

#include <cstdio>

int main() {
    std::printf("test-kutacc-ffn-down: only supported on Linux aarch64\n");
    return 0;
}

#else

#define _GNU_SOURCE 1

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <arm_bf16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include <dlfcn.h>
#include <elf.h>
#include <link.h>
#include <sys/types.h>

// ---------------------------------------------------------------------------
// small helpers
// ---------------------------------------------------------------------------

struct q8_0_block {
    ggml_fp16_t d;
    int8_t qs[32];
};
static_assert(sizeof(q8_0_block) == 34, "Q8_0 block must be 34 bytes");

static float bf16_to_f32(bfloat16_t v) {
    uint16_t u = 0;
    std::memcpy(&u, &v, sizeof(u));
    uint32_t f = (uint32_t) u << 16;
    float r = 0.0f;
    std::memcpy(&r, &f, sizeof(r));
    return r;
}

static bfloat16_t f32_to_bf16(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    if ((u & 0x7f800000u) != 0x7f800000u) {
        u += 0x7fffu + ((u >> 16) & 1u);
    } else if ((u & 0x007fffffu) != 0) {
        u |= 0x00400000u;
    }
    const uint16_t h = (uint16_t) (u >> 16);
    bfloat16_t b;
    std::memcpy(&b, &h, sizeof(h));
    return b;
}

static double now_ms() {
    using clk = std::chrono::steady_clock;
    return std::chrono::duration<double, std::milli>(clk::now().time_since_epoch()).count();
}

static double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

static void stage(const char * msg) {
    std::fprintf(stderr, "[stage] %s\n", msg);
    std::fflush(stderr);
}

// same default heuristic as the sglang tiling table: split_n * split_k == threads,
// tile_k closest to 2048, then the largest tile_n
static bool auto_tiling(int64_t n, int64_t k, int64_t threads, int64_t & tile_n, int64_t & tile_k) {
    bool found = false;
    int64_t best_dk = 0, best_tn = 0, best_tk = 0;
    for (int64_t tk = 4; tk <= k; tk += 4) {
        if (k % tk != 0) continue;
        for (int64_t tn = 32; tn <= n; tn += 4) {
            if (n % tn != 0) continue;
            if ((n / tn) * (k / tk) != threads) continue;
            const int64_t dk = std::llabs(tk - 2048);
            if (!found || dk < best_dk || (dk == best_dk && tn > best_tn)) {
                found = true;
                best_dk = dk;
                best_tn = tn;
                best_tk = tk;
            }
        }
    }
    tile_n = best_tn;
    tile_k = best_tk;
    return found;
}

// ---------------------------------------------------------------------------
// dlopen symbol lookup for C++ mangled exports
// ---------------------------------------------------------------------------

struct symbol_search {
    const char * needle;
    void * found;
    ElfW(Addr) base;
    std::vector<std::string> * names;
    size_t max_names;
};

static int find_symbol_cb(struct dl_phdr_info * info, size_t, void * data) {
    symbol_search * st = (symbol_search *) data;
    if (info->dlpi_addr != st->base) return 0;

    ElfW(Addr) lo = ~(ElfW(Addr)) 0;
    ElfW(Addr) hi = 0;
    for (int i = 0; i < info->dlpi_phnum; ++i) {
        const ElfW(Phdr) & ph = info->dlpi_phdr[i];
        if (ph.p_type != PT_LOAD) continue;
        const ElfW(Addr) a = info->dlpi_addr + ph.p_vaddr;
        lo = std::min(lo, a);
        hi = std::max(hi, a + ph.p_memsz);
    }
    auto in_range = [&](ElfW(Addr) p, size_t sz) {
        return p >= lo && p <= hi && sz <= hi - p;
    };

    for (int i = 0; i < info->dlpi_phnum; ++i) {
        const ElfW(Phdr) & ph = info->dlpi_phdr[i];
        if (ph.p_type != PT_DYNAMIC) continue;

        const ElfW(Dyn) * dyn = (const ElfW(Dyn) *) (info->dlpi_addr + ph.p_vaddr);
        ElfW(Addr) symtab = 0, strtab = 0, hash = 0, gnuhash = 0;
        size_t strsz = 0;
        for (; dyn->d_tag != DT_NULL; ++dyn) {
            switch (dyn->d_tag) {
                case DT_SYMTAB:   symtab  = dyn->d_un.d_ptr; break;
                case DT_STRTAB:   strtab  = dyn->d_un.d_ptr; break;
                case DT_STRSZ:    strsz   = dyn->d_un.d_val; break;
                case DT_HASH:     hash    = dyn->d_un.d_ptr; break;
                case DT_GNU_HASH: gnuhash = dyn->d_un.d_ptr; break;
                default: break;
            }
        }
        if (!symtab || !strtab) return 0;

        // ld.so relocates the DT_* pointers in most cases; normalize offsets
        // in case the dynamic section still holds load-bias relative values
        auto fix_ptr = [&](ElfW(Addr) p) -> ElfW(Addr) {
            return (p != 0 && p < st->base) ? p + st->base : p;
        };
        symtab  = fix_ptr(symtab);
        strtab  = fix_ptr(strtab);
        hash    = fix_ptr(hash);
        gnuhash = fix_ptr(gnuhash);

        size_t nsym = 0;
        if (hash && in_range(hash, 2 * sizeof(uint32_t))) {
            nsym = ((const uint32_t *) hash)[1];
        } else if (gnuhash && in_range(gnuhash, 4 * sizeof(uint32_t))) {
            const uint32_t * g = (const uint32_t *) gnuhash;
            const uint32_t nbuckets = g[0];
            const uint32_t symoffset = g[1];
            const uint32_t bloom_size = g[2];
            if (!in_range(gnuhash, (size_t) (4 + bloom_size + nbuckets) * sizeof(uint32_t))) {
                return 0;
            }
            const uint32_t * buckets = g + 4 + bloom_size;
            const uint32_t * chain = buckets + nbuckets;
            size_t last = symoffset;
            for (uint32_t b = 0; b < nbuckets; ++b) {
                uint32_t idx = buckets[b];
                if (idx < symoffset) continue;
                while (idx < (1u << 20) && in_range((ElfW(Addr)) &chain[idx - symoffset], sizeof(uint32_t)) &&
                       !(chain[idx - symoffset] & 1u)) {
                    ++idx;
                }
                last = std::max(last, (size_t) idx);
            }
            nsym = last + 1;
        } else {
            return 0;
        }
        nsym = std::min<size_t>(nsym, 1u << 20);

        const ElfW(Sym) * syms = (const ElfW(Sym) *) symtab;
        const char * strs = (const char *) strtab;
        if (!in_range(symtab, sizeof(ElfW(Sym))) || !in_range(strtab, strsz)) {
            return 0;
        }
        for (size_t s = 0; s < nsym; ++s) {
            if (!in_range(symtab + s * sizeof(ElfW(Sym)), sizeof(ElfW(Sym)))) break;
            if (syms[s].st_shndx == SHN_UNDEF) continue;
            if (ELF64_ST_TYPE(syms[s].st_info) != STT_FUNC) continue;
            if (syms[s].st_name >= strsz) continue;
            if (std::strstr(strs + syms[s].st_name, st->needle) != nullptr) {
                if (st->names != nullptr) {
                    if (st->names->size() < st->max_names) {
                        st->names->push_back(strs + syms[s].st_name);
                    }
                } else {
                    st->found = (void *) (info->dlpi_addr + syms[s].st_value);
                    return 1;
                }
            }
        }
        return 0;
    }
    return 0;
}

static void * find_symbol(void * handle, const char * needle) {
    struct link_map * lm = nullptr;
    if (dlinfo(handle, RTLD_DI_LINKMAP, &lm) != 0 || lm == nullptr) {
        return nullptr;
    }
    symbol_search st = { needle, nullptr, lm->l_addr, nullptr, 0 };
    dl_iterate_phdr(find_symbol_cb, &st);
    return st.found;
}

// print exported symbol names that contain substr (diagnostics for KUPL init)
[[maybe_unused]] static std::vector<std::string> list_symbols(void * handle, const char * substr, size_t max_names) {
    std::vector<std::string> names;
    struct link_map * lm = nullptr;
    if (dlinfo(handle, RTLD_DI_LINKMAP, &lm) != 0 || lm == nullptr) {
        return names;
    }
    symbol_search st = { substr, nullptr, lm->l_addr, &names, max_names };
    dl_iterate_phdr(find_symbol_cb, &st);
    return names;
}

// ---------------------------------------------------------------------------
// Kutacc ABI subset (same types as kutacc.h)
// ---------------------------------------------------------------------------

using tiling_block = std::tuple<int64_t, int64_t, int64_t>;

struct kutacc_api {
    int64_t (* get_thread_num)();
    void (* global_parallel_launch)(const std::function<void()> &);
    void (* parallel_for)(int64_t, int64_t, int64_t, const std::function<void(int64_t, int64_t)> &);
    void (* s8_gemm_pack)(int64_t, int64_t, int64_t, int64_t, int8_t *, int8_t *, int64_t, bool, int *);
    void (* s8_s8_gemm_bf16_dq)(int64_t, int64_t, int64_t, tiling_block, int8_t *, int8_t *, int8_t *, float *,
                                float *, bfloat16_t *, bfloat16_t *);
    void (* quant)(int64_t, int64_t, const bfloat16_t *, int64_t, int8_t *, int64_t, float *);
};

static bool load_kutacc(const std::string & path, kutacc_api & api) {
    void * lib = dlopen(path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (lib == nullptr) {
        std::fprintf(stderr, "dlopen(%s) failed: %s\n", path.c_str(), dlerror());
        return false;
    }

    api.get_thread_num      = (decltype(api.get_thread_num))      find_symbol(lib, "14get_thread_numEv");
    api.global_parallel_launch = (decltype(api.global_parallel_launch)) find_symbol(lib, "22global_parallel_launchE");
    api.parallel_for        = (decltype(api.parallel_for))        find_symbol(lib, "12parallel_forE");
    api.s8_gemm_pack        = (decltype(api.s8_gemm_pack))        find_symbol(lib, "12s8_gemm_packE");
    api.s8_s8_gemm_bf16_dq  = (decltype(api.s8_s8_gemm_bf16_dq))  find_symbol(lib, "18s8_s8_gemm_bf16_dqE");
    api.quant               = (decltype(api.quant))               find_symbol(lib, "5quantE");

    // the ELF scan and dlsym must agree; a mismatch means the scan picked a wrong address
    {
        void * via_dlsym = dlsym(lib, "_ZN6kutacc14get_thread_numEv");
        std::fprintf(stderr, "dbg: get_thread_num scan=%p dlsym=%p\n",
                     (void *) api.get_thread_num, via_dlsym);
    }

    const bool ok = api.get_thread_num && api.global_parallel_launch && api.parallel_for && api.s8_gemm_pack &&
                    api.s8_s8_gemm_bf16_dq && api.quant;
    if (!ok) {
        std::fprintf(stderr, "failed to resolve kutacc symbols in %s\n", path.c_str());
        std::fprintf(stderr, "exported names containing 'gemm' (first 40):\n");
        for (const std::string & name : list_symbols(lib, "gemm", 40)) {
            std::fprintf(stderr, "  %s\n", name.c_str());
        }
        std::fprintf(stderr, "exported names containing 'quant' (first 20):\n");
        for (const std::string & name : list_symbols(lib, "quant", 20)) {
            std::fprintf(stderr, "  %s\n", name.c_str());
        }
        std::fprintf(stderr, "check with: nm -D %s | c++filt | grep -E 's8_gemm_pack|s8_s8_gemm_bf16_dq|quant'\n",
                     path.c_str());
        return false;
    }
    return true;
}

// per-row f32 -> int8 quant, same scale rule as kutacc::quant but without the
// bf16 intermediate that llama.cpp activations do not have
static void quant_f32_rows(const float * x, int64_t m, int64_t k, int8_t * out, float * scale,
                           void (* parallel_for)(int64_t, int64_t, int64_t,
                                                 const std::function<void(int64_t, int64_t)> &)) {
    parallel_for(0, m, 1, [&](int64_t begin, int64_t end) {
        for (int64_t r = begin; r < end; ++r) {
            const float * xr = x + r * k;
            float mx = 0.0f;
            for (int64_t i = 0; i < k; ++i) {
                mx = std::max(mx, std::fabs(xr[i]));
            }
            const float s = mx / 127.0f;
            scale[r] = s;
            const float inv = s > 0.0f ? 1.0f / s : 0.0f;
            int8_t * yr = out + r * k;
            for (int64_t i = 0; i < k; ++i) {
                long q = std::lrintf(xr[i] * inv);
                q = std::max(-127L, std::min(127L, q));
                yr[i] = (int8_t) q;
            }
        }
    });
}

// ---------------------------------------------------------------------------
// error statistics
// ---------------------------------------------------------------------------

struct err_stats {
    double max_abs;
    double rms;
    double rel_rms;
    double cos;
};

static err_stats compare(const float * ref, const float * got, size_t n) {
    err_stats st = { 0.0, 0.0, 0.0, 0.0 };
    double err2 = 0.0, ref2 = 0.0, got2 = 0.0, dot = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i];
        const double g = got[i];
        const double e = g - r;
        st.max_abs = std::max(st.max_abs, std::fabs(e));
        err2 += e * e;
        ref2 += r * r;
        got2 += g * g;
        dot  += g * r;
    }
    st.rms = std::sqrt(err2 / (double) n);
    st.rel_rms = ref2 > 0.0 ? std::sqrt(err2 / ref2) : 0.0;
    st.cos = (got2 > 0.0 && ref2 > 0.0) ? dot / std::sqrt(got2 * ref2) : 1.0;
    return st;
}

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------

struct args {
    std::string model;
    std::string tensor = "blk.0.ffn_down.weight";
    std::string kutacc = "libkutacc.so";
    int64_t m = 750;
    int64_t tile_n = 0;
    int64_t tile_k = 0;
    bool tiling_explicit = false;
    int threads = 38;
    int reps = 20;
    bool no_kutacc = false;
};

static bool parse_args(int argc, char ** argv, args & a) {
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", what);
                std::exit(1);
            }
            return argv[++i];
        };
        if (k == "-m" || k == "--model") {
            a.model = next("--model");
        } else if (k == "-t" || k == "--tensor") {
            a.tensor = next("--tensor");
        } else if (k == "--kutacc") {
            a.kutacc = next("--kutacc");
        } else if (k == "-M" || k == "--tokens") {
            a.m = std::atoll(next("--tokens"));
        } else if (k == "--tile-n") {
            a.tile_n = std::atoll(next("--tile-n"));
            a.tiling_explicit = true;
        } else if (k == "--tile-k") {
            a.tile_k = std::atoll(next("--tile-k"));
            a.tiling_explicit = true;
        } else if (k == "--threads") {
            a.threads = std::atoi(next("--threads"));
        } else if (k == "--reps") {
            a.reps = std::atoi(next("--reps"));
        } else if (k == "--no-kutacc") {
            a.no_kutacc = true;
        } else if (k == "-h" || k == "--help") {
            std::printf("usage: %s -m MODEL.gguf [-t TENSOR] [--kutacc LIB] [-M TOKENS] "
                        "[--tile-n N] [--tile-k K] [--threads N] [--reps N] [--no-kutacc]\n", argv[0]);
            std::exit(0);
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", k.c_str());
            return false;
        }
    }
    if (a.model.empty()) {
        std::fprintf(stderr, "missing -m MODEL.gguf\n");
        return false;
    }
    if ((a.tile_n <= 0) != (a.tile_k <= 0)) {
        std::fprintf(stderr, "give both --tile-n and --tile-k, or neither for the auto plan\n");
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    args a;
    if (!parse_args(argc, argv, a)) {
        return 1;
    }

    const char * kmp = std::getenv("KMP_AFFINITY");
    const char * omp = std::getenv("OMP_NUM_THREADS");
    std::printf("env         : KMP_AFFINITY=%s OMP_NUM_THREADS=%s KUPL_EXECUTOR_COUNT=%s\n",
                kmp ? kmp : "(unset)", omp ? omp : "(unset)",
                std::getenv("KUPL_EXECUTOR_COUNT") ? std::getenv("KUPL_EXECUTOR_COUNT") : "(unset)");
    if (kmp == nullptr || std::strcmp(kmp, "scatter") != 0) {
        std::fprintf(stderr, "WARNING: KMP_AFFINITY=scatter is required, else the ggml baseline runs on one core\n");
    }
    if (omp != nullptr) {
        std::fprintf(stderr, "WARNING: OMP_NUM_THREADS is set, unset it before the run\n");
    }

    // load kutacc before ggml: KUPL sizes its executor pool at load time, and ggml's
    // OpenMP initialization changes that state (kupl_get_num_executors() drops to 1)
    kutacc_api api = {};
    int64_t n_threads = 0;

    if (!a.no_kutacc) {
        stage("kutacc: dlopen (before ggml init)");
        if (!load_kutacc(a.kutacc, api)) {
            return 1;
        }

        int (* kupl_num_executors)() = nullptr;
        {
            void * kupl = dlopen("libkupl.so.1", RTLD_NOW | RTLD_GLOBAL);
            if (kupl == nullptr) {
                kupl = dlopen("libkupl.so", RTLD_NOW | RTLD_GLOBAL);
            }
            if (kupl != nullptr) {
                kupl_num_executors = (int (*)()) dlsym(kupl, "kupl_get_num_executors");
            }
            std::fprintf(stderr, "dbg: kupl_get_num_executors=%d (%s)\n",
                         kupl_num_executors != nullptr ? kupl_num_executors() : -1,
                         kupl != nullptr ? "libkupl loaded" : "libkupl not found");
        }

        n_threads = api.get_thread_num();
        if (n_threads <= 0 && kupl_num_executors != nullptr) {
            // kutacc reserves one executor for the calling thread
            const int n = kupl_num_executors();
            if (n > 0) {
                n_threads = n - 1;
            }
        }
        std::fprintf(stderr, "dbg: kutacc thread_num=%lld, used=%lld\n",
                     (long long) api.get_thread_num(), (long long) n_threads);
    }

    // ---- read the Q8_0 tensor straight from the GGUF file ----
    struct gguf_init_params gp = { /*no_alloc=*/ true, /*ctx=*/ nullptr };
    struct gguf_context * gctx = gguf_init_from_file(a.model.c_str(), gp);
    if (gctx == nullptr) {
        std::fprintf(stderr, "failed to open GGUF: %s\n", a.model.c_str());
        return 1;
    }
    const int64_t tid = gguf_find_tensor(gctx, a.tensor.c_str());
    if (tid < 0) {
        std::fprintf(stderr, "tensor not found: %s\n", a.tensor.c_str());
        gguf_free(gctx);
        return 1;
    }

    int64_t ne[4] = { 1, 1, 1, 1 };
    std::memcpy(ne, gguf_get_tensor_ne(gctx, tid), sizeof(ne));
    const enum ggml_type type = gguf_get_tensor_type(gctx, tid);
    const size_t off = gguf_get_data_offset(gctx) + gguf_get_tensor_offset(gctx, tid);
    const size_t bytes = gguf_get_tensor_size(gctx, tid);
    gguf_free(gctx);

    if (type != GGML_TYPE_Q8_0 || ne[2] != 1 || ne[3] != 1) {
        std::fprintf(stderr, "tensor %s must be 2D Q8_0, got type %s\n", a.tensor.c_str(),
                     ggml_type_name(type));
        return 1;
    }

    const int64_t K = ne[0]; // input features, contiguous in the GGUF tensor
    const int64_t N = ne[1]; // output features
    const int64_t M = a.m;
    if (K % 32 != 0) {
        std::fprintf(stderr, "bad shape: K=%lld is not a multiple of 32\n", (long long) K);
        return 1;
    }
    if ((size_t) (N * K / 32 * 34) != bytes) {
        std::fprintf(stderr, "tensor size mismatch: expected %zu, got %zu\n", (size_t) (N * K / 32 * 34), bytes);
        return 1;
    }

    std::printf("tensor      : %s  N(out)=%lld K(in)=%lld M=%lld  Q8_0 %.2f MiB\n", a.tensor.c_str(),
                (long long) N, (long long) K, (long long) M, bytes / 1048576.0);

    std::vector<uint8_t> raw(bytes);
    {
        FILE * f = std::fopen(a.model.c_str(), "rb");
        if (f == nullptr || ::fseeko(f, (off_t) off, SEEK_SET) != 0 ||
            std::fread(raw.data(), 1, bytes, f) != bytes) {
            std::fprintf(stderr, "failed to read tensor data\n");
            if (f) std::fclose(f);
            return 1;
        }
        std::fclose(f);
    }

    // ---- requantize Q8_0 blocks (per 32) to per-row int8 ----
    // The GGUF layout is ne[0] = K contiguous, ne[1] = N rows, so each weight
    // row is one output channel with K contiguous values.
    const int64_t bpr = K / 32;
    const q8_0_block * blocks = (const q8_0_block *) raw.data();

    std::vector<float> w_row_max(N, 0.0f);
    for (int64_t n = 0; n < N; ++n) {
        const q8_0_block * row = blocks + n * bpr;
        for (int64_t b = 0; b < bpr; ++b) {
            w_row_max[n] = std::max(w_row_max[n], ggml_fp16_to_fp32(row[b].d));
        }
    }

    std::vector<int8_t> w_i8((size_t) N * K);
    double w_err2 = 0.0, w_ref2 = 0.0;
    for (int64_t n = 0; n < N; ++n) {
        const q8_0_block * row = blocks + n * bpr;
        const float scale = w_row_max[n];
        for (int64_t b = 0; b < bpr; ++b) {
            const float d = ggml_fp16_to_fp32(row[b].d);
            const float ratio = scale > 0.0f ? d / scale : 0.0f;
            for (int i = 0; i < 32; ++i) {
                const int64_t k = b * 32 + i;
                const float w0 = (float) row[b].qs[i] * d;
                long q = 0;
                if (scale > 0.0f) {
                    q = std::lrintf((float) row[b].qs[i] * ratio);
                    q = std::max(-127L, std::min(127L, q));
                }
                w_i8[(size_t) n * K + k] = (int8_t) q;
                const double e = (double) q * scale - w0;
                w_err2 += e * e;
                w_ref2 += (double) w0 * w0;
            }
        }
    }
    std::printf("weight      : per-row int8 requant rel error %.4f%%\n", 100.0 * std::sqrt(w_err2 / w_ref2));

    // ---- activation matrix ----
    std::mt19937 rng(12345);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) M * K);
    for (int64_t i = 0; i < M * K; ++i) {
        x[i] = nd(rng);
    }
    for (int64_t r = 0; r < M; r += 97) {
        for (int64_t k = 0; k < K; ++k) {
            x[(size_t) r * K + k] *= 8.0f;
        }
    }

    // ---- path A: ggml Q8_0 mul_mat ----
    stage("ggml baseline: create graph");
    struct ggml_init_params ip = { /*mem_size=*/ 64 * 1024 * 1024, /*mem_buffer=*/ nullptr,
                                   /*no_alloc=*/ true };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * src0 = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, K, N);
    struct ggml_tensor * src1 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    struct ggml_tensor * dst  = ggml_mul_mat(ctx, src0, src1);
    struct ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, dst);

    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    if (backend == nullptr) {
        std::fprintf(stderr, "CPU backend init failed\n");
        return 1;
    }
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        std::fprintf(stderr, "backend buffer allocation failed\n");
        return 1;
    }

    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto set_threads = (void (*)(ggml_backend_t, int)) ggml_backend_reg_get_proc_address(
        reg, "ggml_backend_set_n_threads");
    if (set_threads == nullptr) {
        std::fprintf(stderr, "ggml_backend_set_n_threads not available\n");
        return 1;
    }

    ggml_backend_tensor_set(src0, raw.data(), 0, bytes);
    ggml_backend_tensor_set(src1, x.data(), 0, x.size() * sizeof(float));
    stage("ggml baseline: compute");

    std::vector<float> y_ref((size_t) M * N);

    auto run_ggml = [&](int threads, std::vector<double> * times) {
        set_threads(backend, threads);
        for (int r = 0; r < 3; ++r) {
            ggml_backend_graph_compute(backend, gf);
        }
        for (int r = 0; r < a.reps; ++r) {
            const double t0 = now_ms();
            ggml_backend_graph_compute(backend, gf);
            const double t1 = now_ms();
            if (times) times->push_back(t1 - t0);
        }
        ggml_backend_tensor_get(dst, y_ref.data(), 0, y_ref.size() * sizeof(float));
    };

    std::vector<double> t_ggml_38, t_ggml_32;
    run_ggml(a.threads, &t_ggml_38);
    if (a.threads != 32) {
        run_ggml(32, &t_ggml_32);
    }
    stage("ggml baseline: done");
    ggml_backend_buffer_free(buf);
    ggml_backend_free(backend);
    ggml_free(ctx);

    if (a.no_kutacc) {
        const double ms = median(t_ggml_38);
        std::printf("ggml only   : t=%d median %.3f ms, %.1f GFLOP/s\n",
                    a.threads, ms, 2.0 * (double) M * N * K / (ms * 1e6));
        return 0;
    }

    // ---- path B: kutacc int8 SME GEMM ----
    stage("kutacc: thread_num read");

    if (!a.tiling_explicit) {
        if (!auto_tiling(N, K, n_threads, a.tile_n, a.tile_k)) {
            std::fprintf(stderr, "no tiling with (N/tile_n)*(K/tile_k) == %lld for N=%lld K=%lld\n",
                         (long long) n_threads, (long long) N, (long long) K);
            std::fprintf(stderr, "the kernel runs exactly one block per executor, so KUPL_EXECUTOR_COUNT must be "
                                 "a product of divisors of N and K (try 16, 32 or 64 here, not 38)\n");
            return 1;
        }
        std::printf("tiling      : auto tile_n=%lld tile_k=%lld\n", (long long) a.tile_n, (long long) a.tile_k);
    }
    if (K % a.tile_k != 0 || N % a.tile_n != 0) {
        std::fprintf(stderr, "bad tiling: N=%lld K=%lld tile_n=%lld tile_k=%lld\n",
                     (long long) N, (long long) K, (long long) a.tile_n, (long long) a.tile_k);
        return 1;
    }

    const int64_t n_blocks = (N / a.tile_n) * (K / a.tile_k);
    std::printf("kutacc      : %lld executors, %lld blocks (tile %lld x %lld), thread_num == blocks: %s\n",
                (long long) n_threads, (long long) n_blocks, (long long) a.tile_n, (long long) a.tile_k,
                n_threads == n_blocks ? "yes" : "NO");

    if (n_threads != n_blocks) {
        std::fprintf(stderr,
                     "kutacc GEMM requires KUPL_EXECUTOR_COUNT == %lld for this tiling "
                     "(N/tile_n)*(K/tile_k); the kernel computes exactly one block per executor\n",
                     (long long) n_blocks);
        return 2;
    }

    std::vector<int8_t>  w_packed((size_t) N * K);
    std::vector<int8_t>  act_i8((size_t) M * K);
    std::vector<int8_t>  act_packed((size_t) M * K);
    std::vector<float>   act_scale(M + 16, 0.0f);
    std::vector<float>   w_scale(N + 16, 0.0f);
    std::vector<bfloat16_t> x_bf16((size_t) M * K);
    std::vector<bfloat16_t> out_bf16((size_t) M * N);
    const int64_t blocks_in_k = K / a.tile_k;
    std::vector<bfloat16_t> workspace((size_t) blocks_in_k * N * M + 1024);
    for (int64_t n = 0; n < N; ++n) {
        w_scale[n] = w_row_max[n];
    }

    std::vector<double> t_cvt, t_quant, t_gemm, t_total;
    std::vector<double> t_q32, t_total32;

    api.global_parallel_launch([&] {
        api.s8_gemm_pack(N, K, a.tile_n, a.tile_k, w_i8.data(), w_packed.data(), 0, false, nullptr);

        auto cvt = [&] {
            for (size_t i = 0; i < x.size(); ++i) {
                x_bf16[i] = f32_to_bf16(x[i]);
            }
        };
        auto qnt = [&] {
            api.quant(M, K, x_bf16.data(), K, act_i8.data(), K, act_scale.data());
        };
        auto q32 = [&] {
            quant_f32_rows(x.data(), M, K, act_i8.data(), act_scale.data(), api.parallel_for);
        };
        auto gemm = [&] {
            api.s8_s8_gemm_bf16_dq(M, N, K, tiling_block(M, a.tile_n, a.tile_k), act_i8.data(),
                                   act_packed.data(), w_packed.data(), act_scale.data(), w_scale.data(),
                                   out_bf16.data(), workspace.data());
        };

        for (int r = 0; r < 3; ++r) {
            cvt();
            qnt();
            gemm();
        }

        for (int r = 0; r < a.reps; ++r) {
            double t0 = now_ms();
            cvt();
            double t1 = now_ms();
            qnt();
            double t2 = now_ms();
            gemm();
            double t3 = now_ms();
            t_cvt.push_back(t1 - t0);
            t_quant.push_back(t2 - t1);
            t_gemm.push_back(t3 - t2);
            t_total.push_back(t3 - t0);
        }

        q32();
        gemm();
        for (int r = 0; r < a.reps; ++r) {
            const double t0 = now_ms();
            q32();
            const double t1 = now_ms();
            gemm();
            const double t2 = now_ms();
            t_q32.push_back(t1 - t0);
            t_total32.push_back(t2 - t0);
        }
    });

    std::vector<float> y_kt((size_t) M * N);
    for (size_t i = 0; i < y_kt.size(); ++i) {
        y_kt[i] = bf16_to_f32(out_bf16[i]);
    }

    const err_stats es = compare(y_ref.data(), y_kt.data(), y_kt.size());

    const double flops = 2.0 * (double) M * N * K;
    const double ms_g38 = median(t_ggml_38);
    const double ms_g32 = median(t_ggml_32);
    const double ms_gem = median(t_gemm);
    const double ms_tot = median(t_total);
    const double ms_tot32 = median(t_total32);
    const double ms_best = std::min(ms_tot, ms_tot32);

    std::printf("\n%-28s %10s %12s %12s\n", "phase", "median ms", "min ms", "GFLOP/s");
    auto line = [&](const char * name, const std::vector<double> & v) {
        std::printf("%-28s %10.3f %12.3f %12.1f\n", name, median(v),
                    v.empty() ? 0.0 : *std::min_element(v.begin(), v.end()), flops / (median(v) * 1e6));
    };
    char label[64];
    std::snprintf(label, sizeof(label), "ggml Q8_0 mul_mat t=%d", a.threads);
    line(label, t_ggml_38);
    if (!t_ggml_32.empty()) {
        line("ggml Q8_0 mul_mat t=32", t_ggml_32);
    }
    line("kutacc f32->bf16", t_cvt);
    line("kutacc act quant (bf16 path)", t_quant);
    line("kutacc act quant (f32 direct)", t_q32);
    line("kutacc s8 gemm", t_gemm);
    line("kutacc total (bf16 path)", t_total);
    line("kutacc total (f32 direct)", t_total32);

    std::printf("\ncompare vs ggml Q8_0 (t=%d): max_abs=%.4e rms=%.4e rel_rms=%.3f%% cos=%.8f\n",
                a.threads, es.max_abs, es.rms, 100.0 * es.rel_rms, es.cos);

    const double speedup_total_38 = ms_g38 / ms_best;
    const double speedup_total_32 = (ms_g32 > 0.0 ? ms_g32 : ms_g38) / ms_best;
    const double speedup_gemm_38  = ms_g38 / ms_gem;
    const double speedup_gemm_32  = (ms_g32 > 0.0 ? ms_g32 : ms_g38) / ms_gem;

    std::printf("speedup vs ggml t=38: total %.2fx, gemm-only %.2fx\n", speedup_total_38, speedup_gemm_38);
    std::printf("speedup vs ggml t=32: total %.2fx, gemm-only %.2fx\n", speedup_total_32, speedup_gemm_32);

    const bool numeric_ok = es.cos > 0.9999 && es.rel_rms < 0.02;
    const bool speed_ok = speedup_total_38 >= 5.0;
    std::printf("gate: numeric %s, speed %s (need >= 5.0x on total)\n",
                numeric_ok ? "OK" : "FAIL", speed_ok ? "OK" : "FAIL");

    return (numeric_ok && speed_ok) ? 0 : 3;
}

#endif
