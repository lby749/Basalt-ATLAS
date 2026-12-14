#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/model/adapter.hpp"
#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/loader.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/core/load_progress.hpp"
#include "basalt/kernels/iq_kernels.hpp"
#include "basalt/kernels/native_mmvq.hpp"
#include "basalt/models/qwen4exp/kernels/q6k_head.hpp"
#include "basalt/models/qwen4exp/kernels/q80_vhead.hpp"
#include "basalt/models/qwen4exp/kernels/dense_tc.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/core/cuda_cc.hpp"
#include "basalt/kernels/f16_bits.hpp"
#include <cmath>
#include <fstream>
#include <stdexcept>

#include <cuda_runtime.h>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>
#include "basalt/log.hpp"

namespace basalt::core {

NativeHead::~NativeHead() {
    if (i8_) cudaFree(i8_);
    if (vproxy_) cudaFree(vproxy_);
    if (scratch_) cudaFree(scratch_);
    if (weights_) cudaFree(weights_);
}

bool NativeHead::plan_bytes(const std::vector<std::string>& shards, const ModelFile& mf, uint64_t& out,
                            std::string& err) {
    if (const Json* rec = mf.meta().get("head_i8")) {   // the int8 rows, the head's only form
        const Json *in = rec->get("in"), *n = rec->get("out");
        if (in == nullptr || n == nullptr) {
            err = "native head: meta.head_i8 has no shape";
            return false;
        }
        out = basalt::kernels::w8a8_plane_bytes((long long) n->u64(), (int) in->u64());
        return true;
    }
    try {
        const basalt::GgufModel model(shards);
        const basalt::TensorInfo* tensor = model.find("output.weight");
        if (!tensor || !basalt::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2) {
            err = "native head: expected a natively supported output.weight";
            return false;
        }
        out = basalt::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) tensor->shape[0],
                                                        (int) tensor->shape[1]);
        if (tensor->type == 14 && basalt::kernels::q6k_vhead_supported((int) tensor->shape[0], (int) tensor->shape[1], 1))
            out += basalt::kernels::q6k_vproxy_bytes((int64_t) tensor->shape[1]);
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::load(const std::vector<std::string>& shards, const ModelFile& mf, int64_t n_in, int64_t n_out,
                      LoadPlan& reads, std::string& err) {
    if (loaded()) { err = "native head is already loaded"; return false; }
    if (n_in <= 0 || n_out <= 0 || n_in > INT_MAX || n_out > INT_MAX || n_in % 256) {
        err = "native head requires positive int32 dimensions and whole 256-value rows";
        return false;
    }
    if (mf.meta().get("head_i8") != nullptr) return load_i8(mf, n_in, n_out, reads, err);
    try {
        // The architecture is the metadata shard's; output.weight comes from whichever shard holds it (shard 2
        // of Unsloth's UD-Q4_K_XL, whose shard 1 holds no tensor).  GgufModel refuses a duplicate across shards.
        const basalt::GgufModel model(shards);
        err = basalt::model::check_architecture(model.meta());
        if (!err.empty()) return false;
        size_t at = 0;
        const basalt::TensorInfo* tensor = model.find("output.weight", &at);
        const basalt::GgufFile& gguf = model.shard(at);
        if (!tensor || !basalt::kernels::native_mmvq_supported((int) tensor->type) || tensor->shape.size() != 2 ||
            tensor->shape[0] != (uint64_t) n_in || tensor->shape[1] != (uint64_t) n_out) {
            err = "native head: expected a natively supported output.weight with the canonical head dimensions";
            return false;
        }
        const uint64_t bytes = basalt::kernels::native_mmvq_weight_bytes((int) tensor->type, (int) n_in, (int) n_out);
        const uint64_t payload = gguf.file_size() - gguf.data_start();
        if (tensor->offset > payload || bytes > payload - tensor->offset) {
            err = "native head: truncated output.weight payload";
            return false;
        }
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
        void* weights = nullptr;
        void* scratch = nullptr;
        cudaError_t status = cudaMalloc(&weights, bytes);
        if (status == cudaSuccess)
            status = cudaMalloc(&scratch, basalt::kernels::native_q8_1_bytes((int) n_in, 1));
        if (status != cudaSuccess) {
            if (scratch) cudaFree(scratch);
            if (weights) cudaFree(weights);
            err = std::string("native head upload: ") + cudaGetErrorString(status);
            return false;
        }
        LoadItem it;   // read in the caller's pass; finish() rewrites the rows once they have landed
        it.file = reads.file(gguf.path());
        it.off = gguf.data_start() + tensor->offset;
        it.bytes = bytes;
        it.dev = weights;
        it.device = dev;
        reads.add(it);
        weights_ = weights;
        scratch_ = scratch;
        bytes_ = bytes;
        n_in_ = (int) n_in;
        n_out_ = (int) n_out;
        type_ = (int) tensor->type;
        // the verify head's 2-bit copy (packed by finish(); without it the exact head runs), held now with the rows
        if (type_ == 14 && basalt::kernels::q6k_vhead_supported((int) n_in, (int) n_out, 1)) {
            if (cudaMalloc(&vproxy_, basalt::kernels::q6k_vproxy_bytes(n_out)) != cudaSuccess) vproxy_ = nullptr;
            cudaGetLastError();
        }
        return true;
    } catch (const std::exception& error) {
        err = std::string("native head: ") + error.what();
        return false;
    }
}

bool NativeHead::load_i8(const ModelFile& mf, int64_t n_in, int64_t n_out, LoadPlan& reads, std::string& err) {
    const Json* rec = mf.meta().get("head_i8");
    const Json *in = rec->get("in"), *out = rec->get("out"), *so = rec->get("scales_offset");
    const FileRange r = mf.range("head_i8");
    if (in == nullptr || out == nullptr || so == nullptr || r.empty() || (int64_t) in->u64() != n_in ||
        (int64_t) out->u64() != n_out || n_in % 128 != 0 || n_out % 128 != 0) {
        err = "native head: meta.head_i8 does not describe an int8 head of the canonical dimensions";
        return false;
    }
    n_in_ = (int) n_in;
    n_out_ = (int) n_out;
    bytes_ = basalt::kernels::w8a8_plane_bytes(n_out_, n_in_);
    void* p = nullptr;
    if (cudaMalloc(&p, bytes_) != cudaSuccess ||
        cudaMalloc(&scratch_, basalt::kernels::native_q8_1_bytes((int) n_in, 1)) != cudaSuccess) {
        if (p != nullptr) cudaFree(p);
        cudaGetLastError();
        err = "native head: no room for the int8 head";
        return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) dev = 0;
    const int file = reads.file(r.path);
    const uint64_t codes = (uint64_t) n_in_ * (uint64_t) n_out_;
    LoadItem c;
    c.file = file;
    c.off = r.offset;
    c.bytes = codes;
    c.dev = p;
    c.device = dev;
    reads.add(c);
    LoadItem sc = c;
    sc.off = r.offset + so->u64();
    sc.bytes = (uint64_t) n_out_ * 4;
    sc.dev = static_cast<uint8_t*>(p) + ((codes + 15) & ~15ull);
    reads.add(sc);
    i8_ = p;
    return true;
}

bool NativeHead::finish(std::string& err) {
    if (!loaded()) return true;
    // a Q8_0 head in bit planes, rewritten in place: the same bytes per row, read by every kernel of this head
    if (type_ == 8 && basalt::kernels::q80p_supported(n_in_, 1)) {
        basalt::kernels::q80p_pack(weights_, n_in_, n_out_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            err = "native head: the bit planes failed";
            return false;
        }
        planes_ = true;
    }
    if (vproxy_ != nullptr) {   // packed once from the landed rows
        basalt::kernels::q6k_vproxy_pack(weights_, n_out_, vproxy_, nullptr);
        if (cudaDeviceSynchronize() != cudaSuccess) {
            cudaFree(vproxy_);
            vproxy_ = nullptr;
        }
        cudaGetLastError();
    }
    return true;
}

bool NativeHead::run(const float* mixed, float* logits, void* stream, std::string& err) const {
    if (!loaded() || !mixed || !logits || !stream) {
        err = "native head requires loaded weights, device buffers and an explicit stream";
        return false;
    }
    try {
        if (i8_ != nullptr) {   // W8A8 on the int8 rows (the activations rounded once, from the floats)
            basalt::kernels::w8a8_quantize(mixed, scratch_, n_in_, 1, stream);
            basalt::kernels::w8a8_head(i8_, n_in_, n_out_, scratch_, 1, logits, stream);
        } else if (type_ == 13) {
            basalt::kernels::native_q5_k_f32(weights_, mixed, scratch_, logits, n_in_, n_out_, 1, stream);
        } else if (planes_) {
            basalt::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            basalt::kernels::q80p_mmvq(weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        } else {
            basalt::kernels::native_quantize_q8_1(mixed, scratch_, n_in_, 1, stream);
            basalt::kernels::native_mmvq(type_, weights_, scratch_, logits, n_in_, n_out_, 1, stream);
        }
    } catch (const std::exception& error) {
        err = std::string("native head launch: ") + error.what();
        return false;
    }
    const cudaError_t status = cudaPeekAtLastError();
    if (status != cudaSuccess) {
        err = std::string("native head launch: ") + cudaGetErrorString(status);
        return false;
    }
    return true;
}

// ================================ THE NATIVE EMBEDDING ================================

namespace {
const NativeEmbed* g_embed = nullptr;
}
void set_native_embed(const NativeEmbed* e) { g_embed = e; }
const NativeEmbed* native_embed() { return g_embed; }

NativeEmbed::~NativeEmbed() {
    if (hot_) cudaFree(hot_);
    if (host_) cudaFreeHost(host_);
    else if (dev_) cudaFree(const_cast<void*>(dev_));   // the VRAM fallback below
}

bool NativeEmbed::load(const std::vector<std::string>& shards, int64_t n_embd, int64_t n_vocab, LoadPlan& reads, std::string& err) {
    try {
        const basalt::GgufModel model(shards);
        err = basalt::model::check_architecture(model.meta());
        if (!err.empty()) { err = "native embedding: " + err; return false; }
        size_t at = 0;
        const basalt::TensorInfo* t = model.find("token_embd.weight", &at);
        const basalt::GgufFile& gguf = model.shard(at);
        if (!t || t->shape.size() != 2 || t->shape[0] != (uint64_t) n_embd || t->shape[1] != (uint64_t) n_vocab ||
            !basalt::kernels::embed_type_supported((int) t->type) || n_embd % 256) {
            err = "native embedding: token_embd.weight is absent, of another shape, or of a type without a GPU "
                  "dequantizer";
            return false;
        }
        row_ = basalt::kernels::iq_row_bytes((int) t->type, n_embd);
        bytes_ = (uint64_t) row_ * (uint64_t) n_vocab;
        // the table is copied out of the mapping below: a truncated shard must be an error, not a read past EOF
        if (!model.in_bounds(*t, at) || basalt::tensor_payload_bytes(*t) != bytes_) {
            err = "native embedding: token_embd.weight's payload is truncated or not " + std::to_string(bytes_) +
                  " B (" + gguf.path() + ")";
            bytes_ = 0;
            return false;
        }
        LoadItem it;   // the table, read in the caller's pass
        it.file = reads.file(gguf.path());
        it.off = gguf.data_start() + t->offset;
        it.bytes = bytes_;
        if (cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped | cudaHostAllocPortable) != cudaSuccess) {
            // Under WSL2 the driver's pinned/mapped host budget (~1 GiB) can be spent by the GPU contexts
            // themselves (three cards). The table is only gathered from, so keep it in the current device's VRAM
            // instead: it costs its size there and reads faster than over PCIe.
            cudaGetLastError();
            host_ = nullptr;
            void* d = nullptr;
            if (cudaMalloc(&d, bytes_) != cudaSuccess) {
                cudaGetLastError();
                err = "native embedding: cannot pin " + std::to_string(bytes_ >> 20) + " MiB, nor place it in VRAM";
                return false;
            }
            it.dev = d;
            cudaGetDevice(&it.device);
            reads.add(it);
            basalt::log::warn("basalt", "native embedding: cannot pin %llu MiB, kept in VRAM instead",
                         (unsigned long long) (bytes_ >> 20));
            dev_ = d;
        } else {
            it.host = (uint8_t*) host_;
            reads.add(it);
            void* d = nullptr;
            if (cudaHostGetDevicePointer(&d, host_, 0) != cudaSuccess) {
                err = "native embedding: no device alias for the mapped table";
                return false;
            }
            dev_ = d;
            // the hot rows: without the VRAM for them every row stays on the mapped path
            const int64_t n_hot = kHotRows < n_vocab ? kHotRows : n_vocab;
            if (cudaMalloc(&hot_, (size_t) n_hot * row_) == cudaSuccess) {
                n_hot_ = n_hot;
                cudaGetDevice(&hot_device_);
                LoadItem hot;   // copied from the table once it has landed
                hot.from = (const uint8_t*) host_;
                hot.bytes = (uint64_t) n_hot * row_;
                hot.dev = hot_;
                hot.device = hot_device_;
                hot.count = 0;
                reads.add(hot);
            } else {
                if (hot_) cudaFree(hot_);
                hot_ = nullptr;
                cudaGetLastError();
            }
        }
        type_ = (int) t->type;
        t4_file_ = gguf.path();
        t4_offset_ = gguf.data_start() + t->offset;
        n_embd_ = n_embd;
        n_vocab_ = n_vocab;
        return true;
    } catch (const std::exception& e) {
        err = std::string("native embedding: ") + e.what();
        return false;
    }
}

void NativeEmbed::gather_dev(const int32_t* tokens, int64_t n_tok, float* out, void* stream) const {
    int dev = 0;
    cudaGetDevice(&dev);
    const bool hot = dev == hot_device_;
    basalt::kernels::iq_embed_rows(type_, dev_, row_, tokens, n_tok, n_embd_, out, stream, hot ? hot_ : nullptr,
                                   hot ? n_hot_ : 0);
}

void NativeEmbed::gather_one(int64_t token, float* out, void* stream) const {
    int dev = 0;
    cudaGetDevice(&dev);
    const uint8_t* table = (const uint8_t*) (token < n_hot_ && dev == hot_device_ ? hot_ : dev_);
    basalt::kernels::iq_dequant_f32(type_, table + (size_t) token * row_, n_embd_, out, stream);
}

// Independent source-file CPU oracle, run after the entire load plan.
bool NativeEmbed::t4_check_iq4(std::string& err) const {
    if (type_ not_eq 20 || basalt::core::cuda_effective_cc() >= 80) return true;
    if (n_vocab_ <= 0 || n_embd_ <= 0 || row_ not_eq (size_t)(n_embd_ / 32) * 18) {
        err = "T4 IQ4_NL bad row layout"; return false;
    }
    const int32_t probes[] = {0, 11, 1268, 8191, 8192, 9707};
    std::vector<int32_t> ids;
    for (int32_t id : probes) if (id < n_vocab_) ids.push_back(id);
    if (ids.empty()) { err = "T4 IQ4_NL no probe rows"; return false; }
    const size_t words = ids.size() * (size_t)n_embd_;
    std::vector<float> expected(words), result(2 * words);
    std::vector<unsigned char> row(row_), landed(row_);
    std::ifstream f(t4_file_, std::ios::binary);
    constexpr int cb[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
    bool any = false;
    for (size_t t = 0; t < ids.size(); ++t) {
        f.seekg((std::streamoff)(t4_offset_ + (uint64_t)ids[t] * row_));
        f.read((char*)row.data(), (std::streamsize)row.size());
        if (not f) { err = "T4 IQ4_NL source read failed"; return false; }
        const size_t off = (size_t)ids[t]*row_;
        if (host_ not_eq nullptr) {
            if (std::memcmp(row.data(), (const unsigned char*)host_ + off, row_) not_eq 0) {
                err = "T4 IQ4_NL mapped host bytes differ from source at token " + std::to_string(ids[t]); return false;
            }
        } else {
            if (cudaMemcpy(landed.data(), (const unsigned char*)dev_ + off, row_, cudaMemcpyDeviceToHost) not_eq cudaSuccess ||
                std::memcmp(row.data(), landed.data(), row_) not_eq 0) {
                err = "T4 IQ4_NL device bytes differ from source at token " + std::to_string(ids[t]); return false;
            }
        }
        int device = -1;
        if (hot_ not_eq nullptr && ids[t] < n_hot_ && cudaGetDevice(&device) == cudaSuccess && device == hot_device_) {
            if (cudaMemcpy(landed.data(), (const unsigned char*)hot_ + off, row_, cudaMemcpyDeviceToHost) not_eq cudaSuccess ||
                std::memcmp(row.data(), landed.data(), row_) not_eq 0) {
                err = "T4 IQ4_NL hot-row bytes differ from source at token " + std::to_string(ids[t]); return false;
            }
        }
        for (int64_t k = 0; k < n_embd_ / 32; ++k) {
            const auto* b = row.data() + k * 18;
            const float d = basalt::kernels::f32_from_f16((uint16_t)(b[0] | (uint16_t)b[1] << 8));
            for (int j = 0; j < 16; ++j) {
                const size_t at = t * (size_t)n_embd_ + k * 32 + j;
                expected[at] = d * cb[b[2+j] & 15];
                expected[at+16] = d * cb[b[2+j] >> 4];
                any = any || (expected[at] not_eq 0) || (expected[at+16] not_eq 0);
            }
        }
    }
    if (not any) { err = "T4 IQ4_NL source probe rows are all zero"; return false; }
    struct Tmp {
        void* ids = nullptr; void* out = nullptr; cudaStream_t stream = nullptr;
        ~Tmp() { if (stream) cudaStreamSynchronize(stream); if (ids) cudaFree(ids); if (out) cudaFree(out); if (stream) cudaStreamDestroy(stream); }
    } tmp;
    if (cudaStreamCreateWithFlags(&tmp.stream, cudaStreamNonBlocking) not_eq cudaSuccess ||
        cudaMalloc(&tmp.ids, ids.size() * sizeof(int32_t)) not_eq cudaSuccess ||
        cudaMalloc(&tmp.out, 2 * words * sizeof(float)) not_eq cudaSuccess ||
        cudaMemsetAsync(tmp.out, 0xff, 2 * words * sizeof(float), tmp.stream) not_eq cudaSuccess ||
        cudaMemcpyAsync(tmp.ids, ids.data(), ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice, tmp.stream) not_eq cudaSuccess) {
        err = "T4 IQ4_NL probe allocation or input failed"; return false;
    }
    gather_dev((const int32_t*)tmp.ids, (int64_t)ids.size(), (float*)tmp.out, tmp.stream);
    for (size_t t = 0; t < ids.size(); ++t)
        gather_one(ids[t], (float*)tmp.out + words + t * (size_t)n_embd_, tmp.stream);
    if (cudaMemcpyAsync(result.data(), tmp.out, 2 * words * sizeof(float), cudaMemcpyDeviceToHost, tmp.stream) not_eq cudaSuccess ||
        cudaStreamSynchronize(tmp.stream) not_eq cudaSuccess) {
        err = "T4 IQ4_NL probe readback failed"; return false;
    }
    for (size_t i = 0; i < result.size(); ++i) {
        const float want = expected[i % words];
        if (not std::isfinite(want) || result[i] not_eq want) {
            err = "T4 IQ4_NL probe mismatch at token " + std::to_string(ids[(i % words) / n_embd_]) +
                  " element " + std::to_string(i % n_embd_) + " path " + (i < words ? "batch" : "single");
            return false;
        }
    }
    basalt::log::info("basalt", "T4 IQ4_NL independent CPU/GPU probe passed (%zu rows, batch and single)", ids.size());
    return true;
}

}  // namespace basalt::core
