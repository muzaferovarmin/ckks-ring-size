// Separate process: patched OpenFHE symbols never enter Python's OpenFHE runtime.
#include <fideslib.hpp>
#include <openfhe.h>
#include <ciphertext-ser.h>
#include <cryptocontext-ser.h>
#include <key/key-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>
#include <CKKS/AccumulateBroadcast.cuh>
#include <CKKS/Ciphertext.cuh>
#include <CKKS/Context.cuh>
#include <CKKS/KeySwitchingKey.cuh>
#include <CKKS/RNSPoly.cuh>
#include <CKKS/openfhe-interface/RawCiphertext.cuh>
#include <Math.cuh>
#include <cuda_runtime.h>
#include <algorithm>
#include <any>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <tuple>
#include <sstream>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include <unistd.h>
#include "prefetch.h"

using CT = fideslib::Ciphertext<fideslib::DCRTPoly>;
using CPUCT = lbcrypto::Ciphertext<lbcrypto::DCRTPoly>;


// One launch for every lazy accumulate product of a layer. FIDESlib's addMult is one launch
// per call and four calls per product, which left the host (about 30 us per product), not the
// GPU, as the cost. Limb arrays are FIDESlib's device pointer tables, one pointer per limb.
struct FusedProduct { void **t0, **t1, **d2, **f0, **f1, **e0, **e1; };

// FIDESlib's device helpers read its __constant__ prime table, which is not shared with this
// module (the primes read as 0 here), so the kernel gets the primes as an argument and
// multiplies with a double quotient estimate: exact for primes below 2^50.
__device__ __forceinline__ uint64_t mul_mod_(uint64_t a, uint64_t b, uint64_t p, double p_inverse) {
    const uint64_t q = static_cast<uint64_t>(static_cast<double>(a) * static_cast<double>(b) * p_inverse);
    int64_t r = static_cast<int64_t>(a * b - q * p);
    if (r < 0) r += static_cast<int64_t>(p);
    if (r >= static_cast<int64_t>(p)) r -= static_cast<int64_t>(p);
    return static_cast<uint64_t>(r);
}
__device__ __forceinline__ uint64_t add_mod_(uint64_t a, uint64_t b, uint64_t p) {
    const uint64_t c = a + b;
    return c >= p ? c - p : c;
}

// init writes the products instead of adding them: the first batch of an epoch fills freshly
// allocated totals, so it needs neither zeroed memory nor a key-switch per product.
__global__ void fused_lazy_accumulate_(const FusedProduct* products, const uint64_t* primes, const int n,
                                       const bool init) {
    const FusedProduct p = products[blockIdx.z];
    const int limb = blockIdx.y;
    const uint64_t prime = primes[limb];
    const double p_inverse = 1.0 / static_cast<double>(prime);
    uint64_t *t0 = static_cast<uint64_t*>(p.t0[limb]), *t1 = static_cast<uint64_t*>(p.t1[limb]),
             *d2 = static_cast<uint64_t*>(p.d2[limb]);
    const uint64_t *f0 = static_cast<uint64_t*>(p.f0[limb]), *f1 = static_cast<uint64_t*>(p.f1[limb]),
                   *e0 = static_cast<uint64_t*>(p.e0[limb]), *e1 = static_cast<uint64_t*>(p.e1[limb]);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        const uint64_t a0 = mul_mod_(f0[i], e0[i], prime, p_inverse);
        const uint64_t a1 = add_mod_(mul_mod_(f0[i], e1[i], prime, p_inverse),
                                     mul_mod_(f1[i], e0[i], prime, p_inverse), prime);
        const uint64_t a2 = mul_mod_(f1[i], e1[i], prime, p_inverse);
        t0[i] = init ? a0 : add_mod_(t0[i], a0, prime);
        t1[i] = init ? a1 : add_mod_(t1[i], a1, prime);
        d2[i] = init ? a2 : add_mod_(d2[i], a2, prime);
    }
}

// Sum of scalar * input over the inputs of every output ciphertext: the weights of one layer
// in one launch. scalars is [output][input][limb], FIDESlib's own per-limb scalar encoding.
struct FusedCombine { void **t0, **t1; const uint64_t* scalars; };

__global__ void fused_combine_(const FusedCombine* outputs, void*** x0, void*** x1, const uint64_t* primes,
                               const int inputs, const int limbs, const int n) {
    const FusedCombine out = outputs[blockIdx.z];
    const int limb = blockIdx.y;
    const uint64_t prime = primes[limb];
    const double p_inverse = 1.0 / static_cast<double>(prime);
    uint64_t *t0 = static_cast<uint64_t*>(out.t0[limb]), *t1 = static_cast<uint64_t*>(out.t1[limb]);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        uint64_t a0 = t0[i], a1 = t1[i];
        for (int k = 1; k < inputs; ++k) {
            const uint64_t scalar = out.scalars[static_cast<size_t>(k) * limbs + limb];
            a0 = add_mod_(a0, mul_mod_(scalar, static_cast<uint64_t*>(x0[k][limb])[i], prime, p_inverse), prime);
            a1 = add_mod_(a1, mul_mod_(scalar, static_cast<uint64_t*>(x1[k][limb])[i], prime, p_inverse), prime);
        }
        t0[i] = a0;
        t1[i] = a1;
    }
}

static void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

// Ciphertexts must resolve to the canonical context, so the CRT tables that
// deserialization would rebuild for a temporary context are pure overhead.
// Restores the previous setting on every exit path, including exceptions.
struct CrtTablesOff {
    bool previous = lbcrypto::PrecomputeCRTTablesAfterDeserializaton();
    CrtTablesOff() { lbcrypto::DisablePrecomputeCRTTablesAfterDeserializaton(); }
    ~CrtTablesOff() {
        if (previous) lbcrypto::EnablePrecomputeCRTTablesAfterDeserializaton();
    }
    CrtTablesOff(const CrtTablesOff&) = delete;
    CrtTablesOff& operator=(const CrtTablesOff&) = delete;
};

template<class T> T read_file(const std::string& path) {
    T value;
    require(lbcrypto::Serial::DeserializeFromFile(path, value, lbcrypto::SerType::BINARY),
            "Cannot deserialize " + path);
    return value;
}

int main(int argc, char** argv) {
    // FIDESlib diagnostics belong on stderr; stdout is reserved for the protocol.
    int protocol_fd = dup(STDOUT_FILENO);
    if (protocol_fd < 0 || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) return 1;
    std::ofstream reply("/proc/self/fd/" + std::to_string(protocol_fd));
    close(protocol_fd);
    if (!reply.good()) return 1;
    try {
        bool accumulate = false, lazy_relin = false;
        for (int i = 3; i < argc; ++i) {
            const std::string option = argv[i];
            if (option == "accumulate") accumulate = true;
            else if (option == "lazy") lazy_relin = true;
            else require(false, "Usage: heferl-fides-worker PUBLIC_BUNDLE_DIR SLOTS [accumulate] [lazy]");
        }
        require(argc >= 3, "Usage: heferl-fides-worker PUBLIC_BUNDLE_DIR SLOTS [accumulate] [lazy]");
        const std::string root = argv[1];
        const int slots = std::stoi(argv[2]);
        // Slot sums with FIDESlib's hoisted Accumulate; the coordinator must have
        // generated its extra rotation keys (FHE_FIDES_ACCUMULATE).
        constexpr int kAccumulateBStep = 4;  // fides_backend.accumulate_rotations mirrors this
        require(slots > 0 && (slots & (slots - 1)) == 0, "Slots must be a power of two");
        int device_count = 0;
        require(cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0,
                "No CUDA GPU visible");
        require(cudaSetDevice(0) == cudaSuccess, "Cannot select CUDA device 0");
        auto cpu = read_file<lbcrypto::CryptoContext<lbcrypto::DCRTPoly>>(root + "/cc.bin");
        auto pk = read_file<lbcrypto::PublicKey<lbcrypto::DCRTPoly>>(root + "/pubkey.bin");
        require(slots <= static_cast<int>(cpu->GetRingDimension() / 2), "Slots exceed ring dimension");
        std::ifstream mult(root + "/evalmult.bin", std::ios::binary);
        std::ifstream rotations(root + "/evalautomorphism.bin", std::ios::binary);
        require(mult.good() && cpu->DeserializeEvalMultKey(mult, lbcrypto::SerType::BINARY),
                "Cannot load multiplication keys");
        require(rotations.good() && cpu->DeserializeEvalAutomorphismKey(rotations, lbcrypto::SerType::BINARY),
                "Cannot load rotation keys");
        auto cc = std::make_shared<fideslib::CryptoContextImpl<fideslib::DCRTPoly>>();
        cc->self_reference = cc;
        cc->cpu = cpu;
        cc->multiplicative_depth = cpu->GetCryptoParameters()->GetElementParams()->GetParams().size() - 1;
        cc->SetDevices({0});
        cc->SetAutoLoadCiphertexts(true);
        cc->SetAutoLoadPlaintexts(true);
        for (int step = 1; step < slots; step <<= 1) cc->rotation_indexes.push_back(step);
        if (accumulate)
            for (int index : FIDESlib::CKKS::GetAccumulateRotationIndices(kAccumulateBStep, 1, slots))
                if (index & (index - 1)) cc->rotation_indexes.push_back(index);
        auto public_key = std::make_shared<fideslib::PublicKeyImpl<fideslib::DCRTPoly>>();
        public_key->pimpl = pk;
        cc->LoadContext(public_key);
        require(cc->loaded, "FIDESlib GPU context was not loaded");
        // Paired reduce (complex slots): the coordinator adds the conjugation key, automorphism
        // 2N - 1. unit_i holds X^(N/2) in evaluation form in c0: a pointwise product with it
        // multiplies every slot by i exactly and uses no level. It is built on the CPU and loaded
        // like a ciphertext, so FIDESlib's own conversion fixes the limb order and layout.
        const uint32_t conjugation = 2 * cpu->GetRingDimension() - 1;
        CT unit_i;
        if (cpu->GetEvalAutomorphismKeyMap(pk->GetKeyTag()).count(conjugation)) {
            auto& gpu_context = std::any_cast<FIDESlib::CKKS::Context&>(cc->gpu);
            auto raw_key = FIDESlib::CKKS::GetConjugateKeySwitchKey(pk);
            FIDESlib::CKKS::KeySwitchingKey key(gpu_context);
            key.Initialize(raw_key);
            gpu_context->AddRotationKey(static_cast<int>(conjugation), std::move(key));
            CPUCT carrier = cpu->Encrypt(pk, cpu->MakeCKKSPackedPlaintext(std::vector<double>(slots, 0.0)));
            std::vector<int64_t> monomial(cpu->GetRingDimension() / 2 + 1, 0);
            monomial.back() = 1;
            auto elements = carrier->GetElements();
            for (auto& element : elements) {
                element = monomial;  // coefficient form
                element.SetFormat(Format::EVALUATION);
            }
            carrier->SetElements(std::move(elements));
            unit_i = std::make_shared<fideslib::CiphertextImpl<fideslib::DCRTPoly>>(
                fideslib::CryptoContext<fideslib::DCRTPoly>(cc));
            unit_i->cpu = std::move(carrier);
            cc->LoadCiphertext(unit_i);
            cc->Synchronize();
            require(unit_i->loaded, "Multiplication by i did not load to GPU");
        }
        cudaDeviceProp prop{};
        require(cudaGetDeviceProperties(&prop, 0) == cudaSuccess, "Cannot inspect GPU");
        reply << "OK " << prop.name << (accumulate ? " (Accumulate slot sums)" : "")
              << (unit_i ? " (paired reduce)" : "") << std::endl;

        std::unordered_map<unsigned long long, CT> values;
        unsigned long long next = 1;
        std::vector<CT> gradient_weights;
        CT gradient_bias;
        std::vector<CT> gradient_totals;
        CT gradient_bias_total;
        std::unordered_map<int, std::vector<CT>> nn_totals;
        // Lazy relinearization (the "lazy" option, on by default, FHE_FIDES_LAZY_RELIN=0 disables): after the first batch, gradient products
        // are added as raw tensor terms. d0 and d1 go straight into the total's c0 and c1; the
        // c2 term (c1 * c1') is kept here and key-switched once per total in nn_finish*. This
        // replaces one key-switch per product with one per total per epoch.
        std::unordered_map<int, std::vector<std::unique_ptr<FIDESlib::CKKS::RNSPoly>>> nn_d2;
        auto argument = [](std::istringstream& in) {
            std::string value;
            require(bool(in >> std::quoted(value)), "Missing protocol argument");
            return value;
        };
        auto ciphertext = [&](std::istringstream& in) -> CT {
            return values.at(std::stoull(argument(in)));
        };
        auto device = [&](const CT& value) {
            return std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(cc->GetDeviceCiphertext(value->gpu));
        };
        // Sum of all slots, in every slot. Never modifies its argument.
        auto sum_slots = [&](const CT& value) -> CT {
            if (!accumulate) {
                CT result = value;
                for (int step = 1; step < slots; step <<= 1)
                    result = cc->EvalAdd(result, cc->EvalRotate(result, step));
                return result;
            }
            const int packed = device(value)->slots;
            CT result = cc->AccumulateSum(value, slots);  // works on a deep copy
            // Accumulate marks a full-width sum as 1 slot. Every slot holds the sum,
            // so keep the original count that masks and exports expect.
            device(result)->slots = packed;
            return result;
        };
        // A feature or delta ready for raw tensor products: noise degree 1. Fresh inputs arrive
        // at degree 2, and EvalMult would rescale both operands again for every product; here
        // each input is rescaled once per batch, on a copy, because Python still holds the
        // original handle.
        using Device = FIDESlib::CKKS::Ciphertext;
        auto rescaled = [&](const CT& value, std::vector<std::unique_ptr<Device>>& keep) -> Device* {
            auto d = device(value);
            if (d->NoiseLevel != 2) return d.get();
            auto copy = std::make_unique<Device>(d->cc_);
            copy->copy(*d);
            copy->rescale();
            keep.push_back(std::move(copy));
            return keep.back().get();
        };
        // Whether feature * delta can join the total as a raw tensor term: the same level and
        // noise degree as the total, which is what an EvalMult product has.
        auto lazy_compatible = [&](const CT& total, const Device* f, const Device* d) {
            auto t = device(total);
            return t->NoiseLevel == 2 && f->NoiseLevel == 1 && d->NoiseLevel == 1 &&
                   f->getLevel() == d->getLevel() && t->getLevel() == f->getLevel();
        };
        auto lazy_add = [&](CT& total, std::unique_ptr<FIDESlib::CKKS::RNSPoly>& d2,
                            const Device* f, const Device* d) {
            auto t = device(total);
            t->c0.addMult(f->c0, d->c0);
            t->c1.addMult(f->c0, d->c1);
            t->c1.addMult(f->c1, d->c0);
            if (!d2) {
                d2 = std::make_unique<FIDESlib::CKKS::RNSPoly>(t->cc, t->c1.getLevel());
                d2->multElement(f->c1, d->c1);
            } else {
                d2->addMult(f->c1, d->c1);
            }
        };
        // Add queued products with one kernel. cudaDeviceSynchronize before and after orders the
        // launch against FIDESlib's own streams, so no internal event has to be reproduced.
        struct FusedJob { CT* total; FIDESlib::CKKS::RNSPoly* d2; const Device* f; const Device* d; };
        static const bool fused_off = std::getenv("FHE_FIDES_NO_FUSED") != nullptr;  // debugging aid
        FusedProduct* fused_device = nullptr;
        size_t fused_capacity = 0;
        uint64_t* fused_ids = nullptr;
        auto fused_eligible = [&](const CT& total, const FIDESlib::CKKS::RNSPoly* d2, const Device* f, const Device* d) {
            if (fused_off || !d2) return false;
            auto t = device(total);
            return t->c0.GPU.size() == 1 && t->c0.GPU[0].meta.size() <= FIDESlib::MAXP &&
                   t->c0.GPU[0].meta[0].type == FIDESlib::U64 && d2->GPU.size() == 1 &&
                   d2->getLevel() == t->c1.getLevel();
        };
        auto fused_run = [&](const std::vector<FusedJob>& jobs, bool init = false) {
            if (jobs.empty()) return;
            auto first = device(*jobs[0].total);
            // meta lists every limb of the context; this polynomial has level + 1 of them.
            const auto& meta = first->c0.GPU[0].meta;
            const int limbs = first->c0.getLevel() + 1;
            require(limbs > 0 && limbs <= static_cast<int>(meta.size()), "Fused accumulate: bad limb count");
            // The towers of the context's modulus chain, in OpenFHE order; meta[l].id is the tower.
            const auto towers = cpu->GetElementParams()->GetParams();
            std::vector<uint64_t> ids;
            for (int l = 0; l < limbs; ++l) {
                require(meta[l].id >= 0 && meta[l].id < static_cast<int>(towers.size()), "Fused accumulate: unknown tower");
                const uint64_t prime = towers[meta[l].id]->GetModulus().ConvertToInt<uint64_t>();
                require(prime < (1ULL << 50), "Fused accumulate needs primes below 2^50");
                ids.push_back(prime);
            }
            std::vector<FusedProduct> table;
            table.reserve(jobs.size());
            for (const auto& job : jobs) {
                auto t = device(*job.total);
                table.push_back({t->c0.GPU[0].limbptr.data, t->c1.GPU[0].limbptr.data, job.d2->GPU[0].limbptr.data,
                                 job.f->c0.GPU[0].limbptr.data, job.f->c1.GPU[0].limbptr.data,
                                 job.d->c0.GPU[0].limbptr.data, job.d->c1.GPU[0].limbptr.data});
            }
            if (table.size() > fused_capacity) {
                cudaFree(fused_device);
                fused_capacity = table.size();
                require(cudaMalloc(&fused_device, fused_capacity * sizeof(FusedProduct)) == cudaSuccess, "Fused table allocation failed");
            }
            if (!fused_ids) require(cudaMalloc(&fused_ids, FIDESlib::MAXP * sizeof(uint64_t)) == cudaSuccess, "Fused ids allocation failed");
            cudaDeviceSynchronize();
            cudaMemcpy(fused_device, table.data(), table.size() * sizeof(FusedProduct), cudaMemcpyHostToDevice);
            cudaMemcpy(fused_ids, ids.data(), ids.size() * sizeof(uint64_t), cudaMemcpyHostToDevice);
            const int ring = static_cast<int>(cpu->GetRingDimension());
            for (size_t begin = 0; begin < table.size(); begin += 65535) {
                const unsigned count = static_cast<unsigned>(std::min<size_t>(65535, table.size() - begin));
                fused_lazy_accumulate_<<<dim3((ring + 255) / 256, limbs, count), 256>>>(fused_device + begin, fused_ids, ring, init);
            }
            const cudaError_t status = cudaDeviceSynchronize();
            require(status == cudaSuccess, std::string("Fused accumulate kernel failed: ") + cudaGetErrorString(status));
        };
        // sum_k weight(k) * inputs[k] for one output ciphertext. The first term is an ordinary
        // EvalMult, which creates the output handle. The others add into it from inputs rescaled
        // once per layer: EvalMult by a scalar would rescale a copy of every degree-2 input on
        // every call. Scalars use FIDESlib's own per-limb encoding, so values match EvalMult.
        std::unique_ptr<FIDESlib::CKKS::RNSPoly> scratch0, scratch1;
        // Outputs whose inputs are all ready for the fused kernel; fused_combine_run adds the
        // rest of their sums, and must run before the outputs are used.
        struct CombineJob { std::shared_ptr<FIDESlib::CKKS::Ciphertext> total; size_t first, stride; };
        std::vector<CombineJob> combine_jobs;
        const double* weights_for_combine_ptr = nullptr;
        std::vector<Device*> combine_inputs;
        uint64_t* combine_primes = nullptr;
        auto fused_combine_run = [&]() {
            if (combine_jobs.empty()) return;
            const auto& total0 = combine_jobs[0].total;
            const int limbs = total0->c0.getLevel() + 1, inputs = static_cast<int>(combine_inputs.size());
            const auto& meta = total0->c0.GPU[0].meta;
            require(limbs > 0 && limbs <= static_cast<int>(meta.size()), "Fused combine: bad limb count");
            const auto towers = cpu->GetElementParams()->GetParams();
            std::vector<uint64_t> primes;
            for (int l = 0; l < limbs; ++l) {
                require(meta[l].id >= 0 && meta[l].id < static_cast<int>(towers.size()), "Fused combine: unknown tower");
                primes.push_back(towers[meta[l].id]->GetModulus().ConvertToInt<uint64_t>());
                require(primes.back() < (1ULL << 50), "Fused combine needs primes below 2^50");
            }
            std::vector<void**> tables0, tables1;
            for (auto* x : combine_inputs) {
                tables0.push_back(x->c0.GPU[0].limbptr.data);
                tables1.push_back(x->c1.GPU[0].limbptr.data);
            }
            std::vector<uint64_t> scalars(combine_jobs.size() * inputs * limbs, 0);
            std::vector<FusedCombine> table(combine_jobs.size());
            for (size_t o = 0; o < combine_jobs.size(); ++o) {
                const auto& job = combine_jobs[o];
                for (int k = 1; k < inputs; ++k) {
                    const auto elem = job.total->cc.ElemForEvalMult(job.total->c0.getLevel(), weights_for_combine_ptr[job.first + k * job.stride]);
                    require(static_cast<int>(elem.size()) >= limbs, "Fused combine: short scalar");
                    std::copy(elem.begin(), elem.begin() + limbs, scalars.begin() + (o * inputs + k) * limbs);
                }
                table[o] = {job.total->c0.GPU[0].limbptr.data, job.total->c1.GPU[0].limbptr.data, nullptr};
            }
            uint64_t* scalars_device = nullptr; FusedCombine* table_device = nullptr;
            void*** x0_device = nullptr; void*** x1_device = nullptr;
            require(cudaMalloc(&scalars_device, scalars.size() * sizeof(uint64_t)) == cudaSuccess &&
                    cudaMalloc(&table_device, table.size() * sizeof(FusedCombine)) == cudaSuccess &&
                    cudaMalloc(&x0_device, inputs * sizeof(void**)) == cudaSuccess &&
                    cudaMalloc(&x1_device, inputs * sizeof(void**)) == cudaSuccess, "Fused combine allocation failed");
            if (!combine_primes) require(cudaMalloc(&combine_primes, FIDESlib::MAXP * sizeof(uint64_t)) == cudaSuccess, "Fused combine allocation failed");
            for (size_t o = 0; o < table.size(); ++o) table[o].scalars = scalars_device + o * inputs * limbs;
            cudaDeviceSynchronize();
            cudaMemcpy(scalars_device, scalars.data(), scalars.size() * sizeof(uint64_t), cudaMemcpyHostToDevice);
            cudaMemcpy(table_device, table.data(), table.size() * sizeof(FusedCombine), cudaMemcpyHostToDevice);
            cudaMemcpy(x0_device, tables0.data(), inputs * sizeof(void**), cudaMemcpyHostToDevice);
            cudaMemcpy(x1_device, tables1.data(), inputs * sizeof(void**), cudaMemcpyHostToDevice);
            cudaMemcpy(combine_primes, primes.data(), primes.size() * sizeof(uint64_t), cudaMemcpyHostToDevice);
            const int ring = static_cast<int>(cpu->GetRingDimension());
            for (size_t begin = 0; begin < table.size(); begin += 65535) {
                const unsigned count = static_cast<unsigned>(std::min<size_t>(65535, table.size() - begin));
                fused_combine_<<<dim3((ring + 255) / 256, limbs, count), 256>>>(table_device + begin, x0_device, x1_device, combine_primes, inputs, limbs, ring);
            }
            const cudaError_t status = cudaDeviceSynchronize();
            cudaFree(scalars_device); cudaFree(table_device); cudaFree(x0_device); cudaFree(x1_device);
            require(status == cudaSuccess, std::string("Fused combine kernel failed: ") + cudaGetErrorString(status));
            combine_jobs.clear();
            combine_inputs.clear();
        };
        auto combine = [&](const std::vector<CT>& inputs, const std::vector<Device*>& ready,
                           const std::vector<double>& weights, size_t first, size_t stride, size_t n) -> CT {
            CT value = cc->EvalMult(inputs[0], weights[first]);
            auto t = device(value);
            // The fused path needs every later input at the output's level and noise degree.
            bool fusable = !fused_off && n > 1 && t->c0.GPU.size() == 1 &&
                           t->c0.GPU[0].meta[0].type == FIDESlib::U64 && t->NoiseLevel == 2;
            for (size_t k = 1; fusable && k < n; ++k)
                fusable = ready[k]->NoiseLevel == 1 && ready[k]->getLevel() == t->getLevel();
            if (fusable) {
                if (combine_jobs.empty()) {
                    combine_inputs.assign(ready.begin(), ready.begin() + n);
                    weights_for_combine_ptr = weights.data();
                }
                combine_jobs.push_back({t, first, stride});
                return value;
            }
            for (size_t k = 1; k < n; ++k) {
                const double weight = weights[first + k * stride];
                const Device* x = ready[k];
                if (x->NoiseLevel == 1 && t->NoiseLevel == 2 && x->getLevel() == t->getLevel()) {
                    if (!scratch0) {
                        scratch0 = std::make_unique<FIDESlib::CKKS::RNSPoly>(t->cc);
                        scratch1 = std::make_unique<FIDESlib::CKKS::RNSPoly>(t->cc);
                    }
                    auto elem = t->cc.ElemForEvalMult(t->c0.getLevel(), weight);
                    scratch0->copy(x->c0);
                    scratch0->multScalar(elem);
                    t->c0.add(*scratch0);
                    scratch1->copy(x->c1);
                    scratch1->multScalar(elem);
                    t->c1.add(*scratch1);
                } else {
                    cc->EvalAddInPlace(value, cc->EvalMult(inputs[k], weight));
                }
            }
            return value;
        };
        // Key-switch each pending c2 term into its total: (c0, c1) += KS(c2).
        auto relinearize_layer = [&](int layer) {
            auto pending = nn_d2.find(layer);
            if (pending == nn_d2.end()) return;
            auto& totals = nn_totals.at(layer);
            for (size_t i = 0; i < pending->second.size(); ++i) {
                auto& d2 = pending->second[i];
                if (!d2) continue;
                auto t = device(totals[i]);
                FIDESlib::CKKS::Ciphertext work(t->cc_);
                work.copy(*t);
                work.c1.copy(*d2);
                work.keySwitch(t->cc.GetEvalKey(t->keyID));  // c0 += ks0(c2), c1 = ks1(c2)
                work.c1.add(t->c1);
                t->c0.copy(work.c0);
                t->c1.copy(work.c1);
                d2.reset();
            }
            cc->Synchronize();
            nn_d2.erase(pending);
        };
        // Sum of the slots that are congruent modulo block, in every slot: every block of
        // block slots then holds the same block partial sums, which add up to sum_slots.
        // log2(slots / block) rotations by block, 2 block, ..., slots / 2.
        auto partial_sum = [&](const CT& value, int block) -> CT {
            if (block == 1) return sum_slots(value);
            if (block == slots) return value;
            // Accumulate rotates by stride * {1, 2, 3} * 4^k. With a power-of-four stride
            // those are all in the stride-1 key set; other strides would need new keys.
            if (accumulate && (block & 0x55555555)) {
                const int packed = device(value)->slots;
                CT result = cc->AccumulateSum(value, slots / block, block);
                device(result)->slots = packed;
                return result;
            }
            CT result = value;
            for (int step = block; step < slots; step <<= 1)
                result = cc->EvalAdd(result, cc->EvalRotate(result, step));
            return result;
        };
        // Block masks, ones on slots [j * block, (j + 1) * block). Encoded on first use at
        // the level the multiplication runs at, so FIDESlib never adjusts a copy, and kept
        // for the run: the same levels recur every epoch. At most slots / block masks per
        // (level, block); the GPU holds one polynomial per mask.
        // one is the value on the ones: 0.5 for the paired reduce.
        std::map<std::tuple<int, int, int, double>, fideslib::Plaintext> block_masks;
        auto block_mask = [&](const CT& value, int block, int j, double one = 1.0) -> fideslib::Plaintext& {
            // OpenFHE level numbering. multPt rescales a degree-2 ciphertext first.
            int level = static_cast<int>(value->GetLevel()) + (device(value)->NoiseLevel == 2 ? 1 : 0);
            auto key = std::make_tuple(level, block, j, one);
            auto found = block_masks.find(key);
            if (found != block_masks.end()) return found->second;
            std::vector<double> mask(slots, 0.0);
            std::fill(mask.begin() + static_cast<size_t>(j) * block,
                      mask.begin() + static_cast<size_t>(j + 1) * block, one);
            return block_masks.emplace(key, cc->MakeCKKSPackedPlaintext(mask, 1, level)).first->second;
        };
        // A new handle with a deep GPU copy, as EvalRotate makes before rotating in place.
        auto clone = [&](const CT& value) -> CT {
            return std::make_shared<fideslib::CiphertextImpl<fideslib::DCRTPoly>>(*value);
        };
        // i * value: pointwise product of both polynomials with X^(N/2), no key-switch, no level.
        auto times_i = [&](const CT& value) -> CT {
            CT result = clone(value);
            auto d = device(result);
            const auto& factor = device(unit_i)->c0;  // all limbs; multElement reads the first level + 1
            d->c0.multElement(factor);
            d->c1.multElement(factor);
            return result;
        };
        auto conjugated = [&](const CT& value) -> CT {
            CT result = clone(value);
            device(result)->conjugate(*device(value));  // one key-switch with key 2N - 1
            return result;
        };
        auto check_block = [&](int block) {
            require(block >= 1 && block <= slots && (block & (block - 1)) == 0,
                    "Pack block must be a power of two in 1..slots");
        };
        std::string line;
        while (std::getline(std::cin, line)) {
            try {
                std::istringstream in(line);
                std::string op;
                in >> op;
                CT result;
                double deserialize_seconds = 0, gpu_load_seconds = 0;
                if (op == "sync") {
                    cc->Synchronize();
                } else if (op == "nn_begin") {
                    nn_totals.clear();
                    nn_d2.clear();
                } else if (op == "nn_accumulate") {
                    int layer = std::stoi(argument(in));
                    int inputs = std::stoi(argument(in));
                    int outputs = std::stoi(argument(in));
                    require(layer >= 0 && inputs > 0 && outputs > 0, "Invalid NN dimensions");
                    std::vector<CT> features, delta;
                    for (int i = 0; i < inputs; ++i) features.push_back(ciphertext(in));
                    for (int i = 0; i < outputs; ++i) delta.push_back(ciphertext(in));
                    auto& total = nn_totals[layer];
                    const size_t size = features.size() * delta.size() + delta.size();
                    require(total.empty() || total.size() == size, "NN gradient shape changed");
                    const bool first = total.empty();
                    // Add each product straight into its total: holding a whole batch of
                    // products first doubled peak GPU memory. Products are fresh, so the
                    // in-place add touches no ciphertext that Python still holds.
                    size_t i = 0;
                    auto& pending = nn_d2[layer];
                    if (lazy_relin && pending.empty()) pending.resize(features.size() * delta.size());
                    std::vector<std::unique_ptr<Device>> keep;
                    std::vector<Device*> ready_features, ready_delta;
                    std::vector<FusedJob> jobs;
                    if (lazy_relin) {
                        for (auto& feature : features) ready_features.push_back(rescaled(feature, keep));
                        for (auto& value : delta) ready_delta.push_back(rescaled(value, keep));
                    }
                    // First batch on the lazy path: each total is a copy of one EvalMult product
                    // per level (it fixes level, scale and noise degree), which the init kernel
                    // overwrites with the raw f * d terms; the c2 term starts in d2. No product
                    // is key-switched, and the second batch takes the fused path too.
                    const bool fused_first = first && lazy_relin && !fused_off;
                    std::map<int, CT> templates;
                    std::map<int, std::vector<FusedJob>> init_jobs;
                    if (first) total.reserve(size);  // init_jobs point into total
                    for (size_t fi = 0; fi < features.size(); ++fi)
                        for (size_t di = 0; di < delta.size(); ++di) {
                            auto& feature = features[fi];
                            auto& value = delta[di];
                            if (fused_first) {
                                const Device* f = ready_features[fi];
                                const Device* d = ready_delta[di];
                                CT& templ = templates[f->getLevel()];
                                if (!templ) templ = cc->EvalMult(value, feature);
                                if (lazy_compatible(templ, f, d)) {
                                    total.push_back(clone(templ));
                                    auto t = device(total.back());
                                    pending[i] = std::make_unique<FIDESlib::CKKS::RNSPoly>(t->cc, t->c1.getLevel());
                                    if (fused_eligible(total.back(), pending[i].get(), f, d)) {
                                        init_jobs[f->getLevel()].push_back({&total.back(), pending[i].get(), f, d});
                                        ++i;
                                        continue;
                                    }
                                    total.pop_back();
                                    pending[i].reset();
                                }
                            }
                            if (!first && lazy_relin && lazy_compatible(total[i], ready_features[fi], ready_delta[di])) {
                                if (fused_eligible(total[i], pending[i].get(), ready_features[fi], ready_delta[di]))
                                    jobs.push_back({&total[i], pending[i].get(), ready_features[fi], ready_delta[di]});
                                else lazy_add(total[i], pending[i], ready_features[fi], ready_delta[di]);
                            } else {
                                auto product = cc->EvalMult(value, feature);
                                if (first) total.push_back(std::move(product));
                                else cc->EvalAddInPlace(total[i], product);
                            }
                            ++i;
                        }
                    for (const auto& group : init_jobs) fused_run(group.second, true);  // one level per launch
                    fused_run(jobs);
                    // Bias totals start as the delta handles themselves, so they must not
                    // be modified in place.
                    for (auto& value : delta) {
                        if (first) total.push_back(value);
                        else total[i] = cc->EvalAdd(total[i], value);
                        ++i;
                    }
                    cc->Synchronize();
                } else if (op == "nn_finish") {
                    int layer = std::stoi(argument(in));
                    auto found = nn_totals.find(layer);
                    require(found != nn_totals.end(), "NN layer has no gradients");
                    relinearize_layer(layer);
                    std::vector<CT> reduced;
                    for (auto& value : found->second) reduced.push_back(sum_slots(value));
                    cc->Synchronize();
                    reply << "OK";
                    for (auto& value : reduced) {
                        auto handle = next++;
                        values.emplace(handle, std::move(value));
                        reply << " " << handle;
                    }
                    reply << std::endl;
                    nn_totals.erase(found);
                    continue;
                } else if (op == "nn_finish_packed") {
                    // Design A of docs/BLOCK_PACKING_PLAN.md: partial slot-sum down to blocks
                    // of B slots, then value p goes to block p mod K of output p / K, with
                    // K = slots / B. The coordinator adds the B partial sums per block after
                    // decryption. B = 1 is exactly the nn_finish + pack_scalars layout.
                    int layer = std::stoi(argument(in));
                    int block = std::stoi(argument(in));
                    check_block(block);
                    auto found = nn_totals.find(layer);
                    require(found != nn_totals.end(), "NN layer has no gradients");
                    relinearize_layer(layer);
                    const size_t per = static_cast<size_t>(slots / block);
                    std::vector<CT> packed;
                    const auto& totals = found->second;
                    for (size_t p = 0; p < totals.size(); ++p) {
                        CT reduced = partial_sum(totals[p], block);
                        CT term = cc->EvalMult(reduced, block_mask(reduced, block, static_cast<int>(p % per)));
                        // Weight and bias totals can sit at different levels, so add out of place.
                        if (p % per == 0) packed.push_back(std::move(term));
                        else packed.back() = cc->EvalAdd(packed.back(), term);
                    }
                    cc->Synchronize();
                    reply << "OK";
                    for (auto& value : packed) {
                        auto handle = next++;
                        values.emplace(handle, std::move(value));
                        reply << " " << handle;
                    }
                    reply << std::endl;
                    nn_totals.erase(found);
                    continue;
                } else if (op == "nn_finish_paired") {
                    // nn_finish_packed with two values per fold, for complex slots, where a
                    // weight gradient is Re t and a bias gradient Re t - Im t = Re (1 + i) t.
                    // With x = t or (1 + i) t, c = x_p + i x_q + conj(x_p - i x_q) is
                    // 2 Re x_p + 2i Re x_q: one conjugation replaces the second fold, and a
                    // block mask of 0.5 removes the 2. Pair r = (2r, 2r + 1) takes the place of
                    // value r of nn_finish_packed. CPU reference: FHEWorkerAdapter.pack_pairs.
                    int layer = std::stoi(argument(in));
                    int block = std::stoi(argument(in));
                    const size_t bias_from = std::stoul(argument(in));
                    check_block(block);
                    require(unit_i != nullptr, "Paired reduce needs the conjugation key (complex slots)");
                    auto found = nn_totals.find(layer);
                    require(found != nn_totals.end(), "NN layer has no gradients");
                    relinearize_layer(layer);
                    const auto& totals = found->second;
                    require(bias_from <= totals.size(), "Bias index exceeds the gradient count");
                    const size_t per = static_cast<size_t>(slots / block);
                    auto prepared = [&](size_t k) -> CT {
                        return k < bias_from ? totals[k] : cc->EvalAdd(totals[k], times_i(totals[k]));
                    };
                    std::vector<CT> packed;
                    for (size_t p = 0, r = 0; p < totals.size(); p += 2, ++r) {
                        CT x = prepared(p), combined;
                        if (p + 1 < totals.size()) {
                            CT y = times_i(prepared(p + 1));
                            combined = cc->EvalAdd(cc->EvalAdd(x, y), conjugated(cc->EvalSub(x, y)));
                        } else {
                            combined = cc->EvalAdd(x, conjugated(x));
                        }
                        CT reduced = partial_sum(combined, block);
                        CT term = cc->EvalMult(reduced, block_mask(reduced, block, static_cast<int>(r % per), 0.5));
                        if (r % per == 0) packed.push_back(std::move(term));
                        else packed.back() = cc->EvalAdd(packed.back(), term);
                    }
                    cc->Synchronize();
                    reply << "OK";
                    for (auto& value : packed) {
                        auto handle = next++;
                        values.emplace(handle, std::move(value));
                        reply << " " << handle;
                    }
                    reply << std::endl;
                    nn_totals.erase(found);
                    continue;
                } else if (op == "nn_expand_weights_paired") {
                    // Complex slots: two weights share one slot as w_p - i w_q (pair r = weights
                    // 2r, 2r + 1, in block r mod K of input r / K). Mask with 0.5, fill every slot,
                    // then x + conj(x) = w_p and i (x - conj(x)) = w_q: one conjugation per pair and
                    // no level. A flagged weight is a bias and becomes b (1 + 1i), so the affine
                    // layer can add it to both samples of a slot. CPU reference:
                    // FHEWorkerAdapter.expand_weights_paired.
                    int block = std::stoi(argument(in));
                    int count = std::stoi(argument(in));
                    int inputs = std::stoi(argument(in));
                    check_block(block);
                    require(unit_i != nullptr, "Paired weights need the conjugation key (complex slots)");
                    const size_t per = static_cast<size_t>(slots / block);
                    const size_t pairs = (static_cast<size_t>(count) + 1) / 2;
                    require(count > 0 && static_cast<size_t>(inputs) == (pairs + per - 1) / per,
                            "Packed weight count does not match the block size");
                    std::vector<bool> is_bias(count);
                    for (int k = 0; k < count; ++k) is_bias[k] = std::stoi(argument(in)) != 0;
                    std::vector<CT> packed;
                    for (int i = 0; i < inputs; ++i) packed.push_back(ciphertext(in));
                    std::vector<CT> expanded;
                    expanded.reserve(count);
                    auto finish = [&](CT weight, int k) {
                        if (is_bias[k]) weight = cc->EvalAdd(weight, times_i(weight));
                        expanded.push_back(std::move(weight));
                    };
                    for (size_t r = 0; r < pairs; ++r) {
                        const CT& source = packed[r / per];
                        CT x = partial_sum(cc->EvalMult(source, block_mask(source, block, static_cast<int>(r % per), 0.5)), block);
                        CT mirrored = conjugated(x);
                        finish(cc->EvalAdd(x, mirrored), static_cast<int>(2 * r));
                        if (2 * r + 1 < static_cast<size_t>(count))
                            finish(times_i(cc->EvalSub(x, mirrored)), static_cast<int>(2 * r + 1));
                    }
                    cc->Synchronize();
                    reply << "OK";
                    for (auto& value : expanded) {
                        auto handle = next++;
                        values.emplace(handle, std::move(value));
                        reply << " " << handle;
                    }
                    reply << std::endl;
                    continue;
                } else if (op == "nn_expand_weights") {
                    // Design B: the inverse of nn_finish_packed. Weight p sits B times in block
                    // p mod K of input p / K; mask it out, then rotate-and-add by B, 2B, ...
                    // so every slot holds it, as a broadcast weight ciphertext would.
                    int block = std::stoi(argument(in));
                    int count = std::stoi(argument(in));
                    int inputs = std::stoi(argument(in));
                    check_block(block);
                    const size_t per = static_cast<size_t>(slots / block);
                    require(count > 0 && static_cast<size_t>(inputs) == (count + per - 1) / per,
                            "Packed weight count does not match the block size");
                    std::vector<CT> packed;
                    for (int i = 0; i < inputs; ++i) packed.push_back(ciphertext(in));
                    std::vector<CT> expanded;
                    expanded.reserve(count);
                    for (size_t p = 0; p < static_cast<size_t>(count); ++p) {
                        const CT& source = packed[p / per];
                        CT value = cc->EvalMult(source, block_mask(source, block, static_cast<int>(p % per)));
                        expanded.push_back(partial_sum(value, block));  // hoisted when Accumulate is on
                    }
                    cc->Synchronize();
                    reply << "OK";
                    for (auto& value : expanded) {
                        auto handle = next++;
                        values.emplace(handle, std::move(value));
                        reply << " " << handle;
                    }
                    reply << std::endl;
                    continue;
                } else if (op == "nn_affine" || op == "nn_propagate") {
                    // One request per layer instead of one per weight. Plaintext weights
                    // arrive row-major as [feature][unit]; the loop keeps the Python
                    // adapter's operation order, so results match it exactly.
                    const int count = std::stoi(argument(in));
                    const int width = std::stoi(argument(in));
                    require(count > 0 && width > 0, "Invalid NN layer dimensions");
                    const bool affine = op == "nn_affine";
                    std::vector<CT> inputs;  // affine: features; propagate: deltas
                    for (int i = 0; i < count; ++i) inputs.push_back(ciphertext(in));
                    const int features = affine ? count : width, units = affine ? width : count;
                    std::vector<double> weights(static_cast<size_t>(features) * units);
                    for (auto& weight : weights) weight = std::stod(argument(in));
                    // value starts as a fresh product, so adding into it in place skips one
                    // ciphertext allocation per weight and touches nothing Python holds.
                    std::vector<CT> outputs;
                    // Rescale each input once, on a copy (Python still holds the handle).
                    std::vector<std::unique_ptr<Device>> keep;
                    std::vector<Device*> ready;
                    if (lazy_relin) for (auto& input : inputs) ready.push_back(rescaled(input, keep));
                    auto sum_of = [&](size_t first, size_t stride, size_t n) {
                        if (!lazy_relin) {
                            CT value = cc->EvalMult(inputs[0], weights[first]);
                            for (size_t k = 1; k < n; ++k)
                                cc->EvalAddInPlace(value, cc->EvalMult(inputs[k], weights[first + k * stride]));
                            return value;
                        }
                        return combine(inputs, ready, weights, first, stride, n);
                    };
                    if (affine) {
                        for (int u = 0; u < units; ++u) {
                            CT value = sum_of(u, units, features);
                            cc->EvalAddInPlace(value, std::stod(argument(in)));
                            outputs.push_back(std::move(value));
                        }
                    } else {
                        for (int f = 0; f < features; ++f)
                            outputs.push_back(sum_of(static_cast<size_t>(f) * units, 1, units));
                    }
                    fused_combine_run();
                    reply << "OK";
                    for (auto& value : outputs) {
                        auto handle = next++;
                        values.emplace(handle, std::move(value));
                        reply << " " << handle;
                    }
                    reply << std::endl;
                    continue;
                } else if (op == "nn_affine_ct" || op == "nn_propagate_ct") {
                    // Ciphertext weights (the worker never holds a plaintext weight). Same layout as
                    // nn_affine / nn_propagate, but the weights, and for affine the biases, arrive
                    // as broadcast ciphertext handles: count, width, inputs, weights [feature][unit],
                    // then the biases. Each output keeps its first product as an ordinary EvalMult,
                    // adds the others as raw tensor terms (one key-switch per output, as in
                    // nn_accumulate) and falls back to EvalMult where levels or noise degrees differ.
                    const int count = std::stoi(argument(in));
                    const int width = std::stoi(argument(in));
                    require(count > 0 && width > 0, "Invalid NN layer dimensions");
                    const bool affine = op == "nn_affine_ct";
                    const int features = affine ? count : width, units = affine ? width : count;
                    std::vector<CT> inputs, weights, biases;
                    for (int i = 0; i < count; ++i) inputs.push_back(ciphertext(in));
                    for (int i = 0; i < features * units; ++i) weights.push_back(ciphertext(in));
                    if (affine) for (int u = 0; u < units; ++u) biases.push_back(ciphertext(in));
                    std::vector<std::unique_ptr<Device>> keep;
                    std::vector<Device*> ready_inputs, ready_weights;
                    for (auto& input : inputs) ready_inputs.push_back(rescaled(input, keep));
                    for (auto& weight : weights) ready_weights.push_back(rescaled(weight, keep));
                    // Expanded weights sit one level below fresh inputs. Drop copies to the common
                    // level so every product after the first joins as a raw tensor term.
                    int common = ready_inputs[0]->getLevel();
                    for (auto* x : ready_inputs) common = std::min(common, static_cast<int>(x->getLevel()));
                    for (auto* w : ready_weights) common = std::min(common, static_cast<int>(w->getLevel()));
                    auto level_to = [&](std::vector<Device*>& list) {
                        for (auto& item : list) {
                            if (item->getLevel() == common) continue;
                            auto copy = std::make_unique<Device>(item->cc_);
                            copy->copy(*item);
                            copy->dropToLevel(common);
                            keep.push_back(std::move(copy));
                            item = keep.back().get();
                        }
                    };
                    level_to(ready_inputs);
                    level_to(ready_weights);
                    auto sum_of = [&](size_t first, size_t stride, size_t n) -> CT {
                        auto weight_at = [&](size_t k) { return first + k * stride; };
                        CT value = cc->EvalMult(inputs[0], weights[weight_at(0)]);
                        static const bool debug = std::getenv("FHE_FIDES_DEBUG_CT") != nullptr;
                        static int shown = 0;
                        if (debug && n > 1 && shown++ < 4) {
                            auto t = device(value);
                            std::cerr << "[ct-op] x level " << ready_inputs[1]->getLevel() << " noise " << ready_inputs[1]->NoiseLevel
                                      << " | w level " << ready_weights[weight_at(1)]->getLevel() << " noise " << ready_weights[weight_at(1)]->NoiseLevel
                                      << " | total level " << t->getLevel() << " noise " << t->NoiseLevel << std::endl;
                        }
                        std::unique_ptr<FIDESlib::CKKS::RNSPoly> d2;
                        for (size_t k = 1; k < n; ++k) {
                            const Device* x = ready_inputs[k];
                            const Device* w = ready_weights[weight_at(k)];
                            if (lazy_relin && x->getLevel() == w->getLevel() && lazy_compatible(value, x, w))
                                lazy_add(value, d2, x, w);
                            else
                                cc->EvalAddInPlace(value, cc->EvalMult(inputs[k], weights[weight_at(k)]));
                        }
                        if (d2) {
                            auto t = device(value);
                            FIDESlib::CKKS::Ciphertext work(t->cc_);
                            work.copy(*t);
                            work.c1.copy(*d2);
                            work.keySwitch(t->cc.GetEvalKey(t->keyID));  // c0 += ks0(c2), c1 = ks1(c2)
                            work.c1.add(t->c1);
                            t->c0.copy(work.c0);
                            t->c1.copy(work.c1);
                        }
                        return value;
                    };
                    std::vector<CT> outputs;
                    // Fused path: output o gets product k from inputs[k] and weights[widx(k, o)].
                    // One launch per k covers every output (distinct totals, so no races): the same
                    // kernel as nn_accumulate, with k = 0 initialising each total and its c2 term.
                    const size_t outs = affine ? units : features, terms = affine ? features : units;
                    auto widx = [&](size_t k, size_t o) { return affine ? k * units + o : o * units + k; };
                    bool fused = lazy_relin && !fused_off;
                    CT templ;
                    if (fused) {
                        templ = cc->EvalMult(inputs[0], weights[widx(0, 0)]);
                        std::vector<CT> probe;
                        for (size_t k = 0; fused && k < terms; ++k)
                            for (size_t o = 0; fused && o < outs; ++o)
                                fused = lazy_compatible(templ, ready_inputs[k], ready_weights[widx(k, o)]);
                    }
                    std::vector<std::unique_ptr<FIDESlib::CKKS::RNSPoly>> d2s;
                    if (fused) {
                        outputs.reserve(outs);  // jobs point into outputs
                        for (size_t o = 0; o < outs; ++o) {
                            outputs.push_back(clone(templ));
                            auto t = device(outputs.back());
                            d2s.push_back(std::make_unique<FIDESlib::CKKS::RNSPoly>(t->cc, t->c1.getLevel()));
                            fused = fused_eligible(outputs.back(), d2s.back().get(), ready_inputs[0], ready_weights[widx(0, o)]);
                            if (!fused) break;
                        }
                        if (!fused) { outputs.clear(); d2s.clear(); }
                    }
                    if (fused) {
                        for (size_t k = 0; k < terms; ++k) {
                            std::vector<FusedJob> jobs;
                            for (size_t o = 0; o < outs; ++o)
                                jobs.push_back({&outputs[o], d2s[o].get(), ready_inputs[k], ready_weights[widx(k, o)]});
                            fused_run(jobs, k == 0);
                        }
                        for (size_t o = 0; o < outs; ++o) {
                            auto t = device(outputs[o]);
                            FIDESlib::CKKS::Ciphertext work(t->cc_);
                            work.copy(*t);
                            work.c1.copy(*d2s[o]);
                            work.keySwitch(t->cc.GetEvalKey(t->keyID));
                            work.c1.add(t->c1);
                            t->c0.copy(work.c0);
                            t->c1.copy(work.c1);
                            if (affine) cc->EvalAddInPlace(outputs[o], biases[o]);
                        }
                    } else if (affine) {
                        for (int u = 0; u < units; ++u) {
                            CT value = sum_of(u, units, features);
                            cc->EvalAddInPlace(value, biases[u]);
                            outputs.push_back(std::move(value));
                        }
                    } else {
                        for (int f = 0; f < features; ++f)
                            outputs.push_back(sum_of(static_cast<size_t>(f) * units, 1, units));
                    }
                    cc->Synchronize();
                    reply << "OK";
                    for (auto& value : outputs) {
                        auto handle = next++;
                        values.emplace(handle, std::move(value));
                        reply << " " << handle;
                    }
                    reply << std::endl;
                    continue;
                } else if (op == "gradient_begin") {
                    int count = std::stoi(argument(in));
                    require(count > 0, "Gradient needs at least one feature");
                    gradient_weights.clear();
                    for (int i = 0; i < count; ++i) gradient_weights.push_back(ciphertext(in));
                    gradient_bias = ciphertext(in);
                    gradient_totals.clear();
                    gradient_bias_total.reset();
                } else if (op == "gradient_accumulate") {
                    int count = std::stoi(argument(in));
                    require(count == static_cast<int>(gradient_weights.size()),
                            "Gradient feature count mismatch");
                    std::vector<CT> features;
                    for (int i = 0; i < count; ++i) features.push_back(ciphertext(in));
                    auto target = ciphertext(in);
                    int rows = std::stoi(argument(in));
                    require(rows > 0 && rows <= slots, "Gradient row count is invalid");

                    auto prediction = gradient_bias;
                    for (int i = 0; i < count; ++i)
                        prediction = cc->EvalAdd(
                            prediction, cc->EvalMult(gradient_weights[i], features[i]));
                    auto error = cc->EvalSub(prediction, target);
                    std::vector<double> mask(slots, 0.0);
                    std::fill(mask.begin(), mask.begin() + rows, 1.0);
                    auto plaintext_mask = cc->MakeCKKSPackedPlaintext(mask);
                    error = cc->EvalMult(error, plaintext_mask);

                    std::vector<CT> chunk;
                    for (auto& feature : features)
                        chunk.push_back(cc->EvalMult(error, feature));
                    if (gradient_totals.empty()) {
                        gradient_totals = std::move(chunk);
                        gradient_bias_total = error;
                    } else {
                        for (int i = 0; i < count; ++i)
                            gradient_totals[i] = cc->EvalAdd(gradient_totals[i], chunk[i]);
                        gradient_bias_total = cc->EvalAdd(gradient_bias_total, error);
                    }
                    cc->Synchronize();
                } else if (op == "gradient_finish") {
                    require(!gradient_totals.empty(), "Gradient has no accumulated chunks");
                    for (auto& value : gradient_totals) value = sum_slots(value);
                    gradient_bias_total = sum_slots(gradient_bias_total);
                    cc->Synchronize();
                    reply << "OK";
                    for (auto& value : gradient_totals) {
                        auto handle = next++;
                        values.emplace(handle, std::move(value));
                        reply << " " << handle;
                    }
                    auto handle = next++;
                    values.emplace(handle, std::move(gradient_bias_total));
                    reply << " " << handle << std::endl;
                    gradient_weights.clear();
                    gradient_bias.reset();
                    gradient_totals.clear();
                    continue;
                } else if (op == "load_prefetched") {
                    using Clock = std::chrono::steady_clock;
                    const int count = std::stoi(argument(in));
                    require(count > 0, "Invalid prefetch file count");
                    std::vector<std::string> paths;
                    for (int i = 0; i < count; ++i) paths.push_back(argument(in));
                    std::vector<unsigned long long> handles;
                    handles.reserve(paths.size());
                    struct Input { CPUCT value; double seconds; };
                    // The fully initialized public context remains canonical.
                    CrtTablesOff crt_tables_off;
                    try {
                        prefetch_files<Input>(paths.size(), 4, [&](size_t i) {
                            auto start = Clock::now();
                            auto source = read_file<CPUCT>(paths[i]);
                            require(source && source->GetCryptoContext() == cpu,
                                    "Ciphertext context mismatch");
                            require(source->GetKeyTag() == pk->GetKeyTag(), "Ciphertext key tag mismatch");
                            return Input{std::move(source),
                                std::chrono::duration<double>(Clock::now() - start).count()};
                        }, [&](size_t, Input source) {
                            deserialize_seconds += source.seconds;
                            cc->Synchronize();
                            auto start = Clock::now();
                            auto value = std::make_shared<fideslib::CiphertextImpl<fideslib::DCRTPoly>>(
                                fideslib::CryptoContext<fideslib::DCRTPoly>(cc));
                            value->cpu = std::move(source.value);
                            cc->LoadCiphertext(value);
                            cc->Synchronize();
                            gpu_load_seconds += std::chrono::duration<double>(Clock::now() - start).count();
                            require(value->loaded, "Input did not load to GPU");
                            auto handle = next++;
                            values.emplace(handle, std::move(value));
                            handles.push_back(handle);
                        });
                    } catch (...) {
                        for (auto handle : handles) values.erase(handle);
                        throw;
                    }
                    reply << "OK " << std::setprecision(12) << deserialize_seconds << " " << gpu_load_seconds;
                    for (auto handle : handles) reply << " " << handle;
                    reply << std::endl;
                    continue;
                } else if (op == "load" || op == "load_timed") {
                    using Clock = std::chrono::steady_clock;
                    if (op == "load_timed") cc->Synchronize();
                    auto started = Clock::now();
                    CPUCT source;
                    {
                        CrtTablesOff crt_tables_off;
                        source = read_file<CPUCT>(argument(in));
                    }
                    auto deserialized = Clock::now();
                    deserialize_seconds = std::chrono::duration<double>(deserialized - started).count();
                    require(source && source->GetCryptoContext() == cpu, "Ciphertext context mismatch");
                    require(source->GetKeyTag() == pk->GetKeyTag(), "Ciphertext key tag mismatch");
                    result = std::make_shared<fideslib::CiphertextImpl<fideslib::DCRTPoly>>(
                        fideslib::CryptoContext<fideslib::DCRTPoly>(cc));
                    result->cpu = source;
                    cc->LoadCiphertext(result);
                    if (op == "load_timed") {
                        cc->Synchronize();
                        gpu_load_seconds = std::chrono::duration<double>(Clock::now() - deserialized).count();
                    }
                } else if (op == "drop") {
                    values.erase(std::stoull(argument(in)));
                } else if (op == "save") {
                    auto ct = ciphertext(in);
                    auto path = argument(in);
                    cc->Synchronize();
                    ct->EnsureLazyCPUCopy();
                    auto& target = std::any_cast<CPUCT&>(ct->cpu);
                    auto gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(
                        cc->GetDeviceCiphertext(ct->gpu));
                    FIDESlib::CKKS::RawCipherText raw;
                    gpu->store(raw);
                    require(target->GetElements()[0].GetNumOfElements() >= static_cast<size_t>(raw.numRes),
                            "GPU result has more limbs than its CPU serialization template");
                    FIDESlib::CKKS::GetOpenFHECipherText(target, raw);
                    require(lbcrypto::Serial::SerializeToFile(path, target, lbcrypto::SerType::BINARY),
                            "Cannot serialize GPU output");
                } else if (op == "save_reduced") {
                    auto ct = ciphertext(in);
                    auto path = argument(in);
                    const int limbs = std::stoi(argument(in));
                    require(limbs >= 1, "Reduced export needs at least one limb");
                    cc->Synchronize();
                    ct->EnsureLazyCPUCopy();
                    auto& templ = std::any_cast<CPUCT&>(ct->cpu);
                    auto gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(
                        cc->GetDeviceCiphertext(ct->gpu));
                    FIDESlib::CKKS::RawCipherText raw;
                    if (gpu->getLevel() + 1 > limbs && gpu->NoiseLevel > 1) {
                        // Equivalent to OpenFHE Compress: rescale first (the scale
                        // 2^80 of a degree-2 result does not fit in one prime), then
                        // drop limbs. Rescale works on a deep GPU copy, so the
                        // original handle stays intact for the backward pass.
                        require(gpu->NoiseLevel == 2, "Cannot reduce a ciphertext with noise-scale degree above 2");
                        auto rescaled = cc->Rescale(ct);
                        cc->Synchronize();
                        std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(
                            cc->GetDeviceCiphertext(rescaled->gpu))->store(raw);
                        require(raw.NoiseLevel == 1, "Rescale did not reach noise-scale degree 1");
                    } else {
                        gpu->store(raw);
                    }
                    if (raw.numRes > limbs) {
                        // Dropping top limbs keeps the scale and the remaining residues.
                        raw.numRes = limbs;
                        raw.sub_0.resize(limbs);
                        raw.sub_1.resize(limbs);
                        if (raw.moduli.size() > static_cast<size_t>(limbs)) raw.moduli.resize(limbs);
                    }
                    // GetOpenFHECipherText rewrites level, scale and degree of its
                    // target, so it gets a copy and the handle's own template is kept.
                    CPUCT out = std::make_shared<lbcrypto::CiphertextImpl<lbcrypto::DCRTPoly>>(*templ);
                    require(out->GetElements()[0].GetNumOfElements() >= static_cast<size_t>(raw.numRes),
                            "GPU result has more limbs than its CPU serialization template");
                    FIDESlib::CKKS::GetOpenFHECipherText(out, raw);
                    require(lbcrypto::Serial::SerializeToFile(path, out, lbcrypto::SerType::BINARY),
                            "Cannot serialize GPU output");
                } else if (op == "levels_remaining") {
                    auto ct = ciphertext(in);
                    cc->Synchronize();
                    auto gpu = std::static_pointer_cast<FIDESlib::CKKS::Ciphertext>(
                        cc->GetDeviceCiphertext(ct->gpu));
                    FIDESlib::CKKS::RawCipherText raw;
                    gpu->store(raw);
                    reply << "OK " << raw.numRes - 1 << std::endl;
                    continue;
                } else {
                    auto left = ciphertext(in);
                    if (op == "sum") {
                        result = sum_slots(left);
                    } else if (op == "multplain") {
                        int n = std::stoi(argument(in));
                        require(n == slots, "Plaintext mask length differs from slots");
                        std::vector<double> data;
                        for (int i = 0; i < n; ++i) data.push_back(std::stod(argument(in)));
                        auto pt = cc->MakeCKKSPackedPlaintext(data);
                        result = cc->EvalMult(left, pt);
                    } else if (op == "addscalar" || op == "subscalar" || op == "multscalar") {
                        double scalar = std::stod(argument(in));
                        if (op == "addscalar") result = cc->EvalAdd(left, scalar);
                        if (op == "subscalar") result = cc->EvalSub(left, scalar);
                        if (op == "multscalar") result = cc->EvalMult(left, scalar);
                    } else {
                        auto right = ciphertext(in);
                        if (op == "add") result = cc->EvalAdd(left, right);
                        else if (op == "sub") result = cc->EvalSub(left, right);
                        else if (op == "mult") result = cc->EvalMult(left, right);
                        else throw std::runtime_error("Unknown operation: " + op);
                    }
                }
                if (result) {
                    require(result->loaded, "Operation did not return a GPU ciphertext");
                    auto handle = next++;
                    values.emplace(handle, std::move(result));
                    reply << "OK " << handle;
                    if (op == "load_timed")
                        reply << " " << std::setprecision(12) << deserialize_seconds << " " << gpu_load_seconds;
                    reply << std::endl;
                } else reply << "OK" << std::endl;
            } catch (const std::exception& e) {
                std::string error = e.what();
                for (char& c : error) if (c == '\n' || c == '\r') c = ' ';
                reply << "ERR " << error << std::endl;
            }
        }
        values.clear();
    } catch (const std::exception& e) {
        std::string error = e.what();
        for (char& c : error) if (c == '\n' || c == '\r') c = ' ';
        reply << "ERR " << error << std::endl;
        return 1;
    }
}
