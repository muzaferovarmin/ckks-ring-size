// Trusted CPU child only. Keys arrive through anonymous pipes, never files or Ray.
#include <openfhe.h>
#include <ciphertext-ser.h>
#include <cryptocontext-ser.h>
#include <key/key-ser.h>
#include <scheme/ckksrns/ckksrns-ser.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <deque>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <poll.h>
#include <sys/resource.h>
#include <vector>

using namespace lbcrypto;
using Clock = std::chrono::steady_clock;
using CT = Ciphertext<DCRTPoly>;
static void require(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
template<class T> T read() {
    T value;
    require(bool(std::cin.read(reinterpret_cast<char*>(&value), sizeof(value))), "Truncated request");
    return value;
}
template<class T> void write(const T& value) {
    std::cout.write(reinterpret_cast<const char*>(&value), sizeof(value));
}
static std::string frame() {
    auto n = read<uint64_t>();
    require(n > 0 && n <= (1ULL << 30), "Invalid frame size");
    std::string value(n, '\0');
    require(bool(std::cin.read(value.data(), n)), "Truncated frame");
    return value;
}
static void frame(const std::string& value) {
    write<uint64_t>(value.size());
    std::cout.write(value.data(), value.size());
}
template<class T> T decode(const std::string& bytes) {
    T value;
    std::istringstream stream(bytes, std::ios::binary);
    Serial::Deserialize(value, stream, SerType::BINARY);
    return value;
}
// One-tower decryption avoids OpenFHE's multiprecision CRT interpolation. It is
// exact while the scaled message fits in q0; keep a margin for activations.
constexpr double kMinDecryptHeadroomBits = 8;
template<class F> auto timed(double& seconds, F function) {
    auto start = Clock::now();
    auto value = function();
    seconds += std::chrono::duration<double>(Clock::now() - start).count();
    return value;
}
// True when the next request (or EOF) can be read without blocking.
static bool input_pending() {
    if (std::cin.rdbuf()->in_avail() > 0) return true;
    pollfd fd{0, POLLIN, 0};
    return poll(&fd, 1, 0) > 0;
}
int main() {
    // Secret-bearing children must not create core dumps.
    rlimit limit{0, 0};
    setrlimit(RLIMIT_CORE, &limit);
    try {
        auto cc = decode<CryptoContext<DCRTPoly>>(frame());
        auto pk = decode<PublicKey<DCRTPoly>>(frame());
        auto sk = decode<PrivateKey<DCRTPoly>>(frame());
        require(pk && sk && pk->GetCryptoContext() == cc && sk->GetCryptoContext() == cc
                && pk->GetKeyTag() == sk->GetKeyTag(), "Trusted key mismatch");
        cc->Enable(LEVELEDSHE);
        const double q0_bits = std::log2(
            cc->GetElementParams()->GetParams()[0]->GetModulus().ConvertToDouble());
        auto compact = [&](const CT& ct) {
            const bool one_limb = ct->GetElements()[0].GetNumOfElements() <= 1;
            auto reduced = one_limb ? ct : cc->Compress(ct, 1);
            if (q0_bits - std::log2(reduced->GetScalingFactor()) >= kMinDecryptHeadroomBits)
                return reduced;
            // A single limb cannot fall back to the full decrypt: it holds only q0.
            require(!one_limb, "One-limb ciphertext has too little headroom to decrypt");
            return ct;
        };
        // The context above keeps the default so its canonical CRT tables exist;
        // request ciphertexts skip the rebuild, which dominates their decode time.
        DisablePrecomputeCRTTablesAfterDeserializaton();
        // Pool of encryptions of zero. Enc(m) = Enc(0) + m has the distribution of a fresh
        // encryption when every zero is consumed once, so the pool is filled while the child
        // would otherwise wait for a request and each pooled ciphertext is moved out on use.
        // FHE_NN_TRUSTED_ZERO_POOL sets its capacity per child (0 turns it off).
        size_t pool_capacity = 64;
        if (const char* text = std::getenv("FHE_NN_TRUSTED_ZERO_POOL"))
            pool_capacity = std::strtoul(text, nullptr, 10);
        std::deque<CT> zeros;
        uint32_t zero_slots = 0;
        bool zero_complex = false;
        auto encode_zero = [&](uint32_t slots, bool complex_slots) {
            if (!complex_slots) return cc->MakeCKKSPackedPlaintext(std::vector<double>(slots, 0.0));
            return cc->MakeCKKSPackedPlaintext(std::vector<std::complex<double>>(slots));
        };
        write<uint32_t>(0);
        std::cout.flush();
        for (;;) {
            while (zero_slots && zeros.size() < pool_capacity && !input_pending())
                zeros.push_back(cc->Encrypt(pk, encode_zero(zero_slots, zero_complex)));
            if (std::cin.peek() == EOF) break;
            uint32_t raw = read<uint32_t>(), samples = read<uint32_t>();
            uint32_t slots = read<uint32_t>(), count = read<uint32_t>();
            // Bit 8: complex slots, two real samples each (sample k in the real part of slot k,
            // sample slots + k in its imaginary part).
            const bool complex_slots = raw & 0x100;
            const uint32_t op = raw & 0xff;
            // Backward deltas are stored conjugated so that feature * delta has the gradient
            // as its real part: the delta op reads and writes them conjugated, the output ops
            // (loss and output delta) only write them so.
            const bool read_conjugated = op == 5, write_conjugated = op >= 5;
            // 1-4 activations, 5 delta, 6 MSE output, 7 softmax / 8 sigmoid cross-entropy output.
            require(op >= 1 && op <= 8 && count > 0 && count <= 4096, "Invalid operation");
            require(op != 7 || count >= 2, "Softmax needs at least two units");
            require(samples > 0 && samples <= (complex_slots ? 2 * slots : slots)
                    && slots <= cc->GetRingDimension()/2, "Invalid packed dimensions");
            double denominator = read<double>();
            require(op < 6 || (std::isfinite(denominator) && denominator > 0), "Invalid loss normalization");
            std::vector<std::string> inputs;
            for (uint32_t i = 0; i < count; ++i) inputs.push_back(frame());
            std::vector<double> aux(op >= 5 ? count * samples : 0);
            for (auto& value : aux) {
                value = read<double>();
                require(std::isfinite(value), "Nonfinite trusted auxiliary value");
            }
            // deserialize, decrypt, decode, transform, encode, encrypt, serialize
            if (zero_slots != slots || zero_complex != complex_slots) {
                zeros.clear();  // A new packing needs matching zeros.
                zero_slots = pool_capacity ? slots : 0;
                zero_complex = complex_slots;
            }
            std::array<double, 7> times{};
            std::vector<std::string> outputs;
            std::vector<double> derivatives;
            double loss = 0;
            // Decrypt every unit before transforming: softmax couples the units of a row.
            std::vector<std::vector<double>> units;
            for (uint32_t unit = 0; unit < count; ++unit) {
                auto ct = timed(times[0], [&] { return decode<CT>(inputs[unit]); });
                require(ct && ct->GetCryptoContext() == cc && ct->GetKeyTag() == pk->GetKeyTag(),
                        "Trusted ciphertext context or key mismatch");
                Plaintext pt;
                timed(times[1], [&] { cc->Decrypt(sk, compact(ct), &pt); return 0; });
                units.push_back(timed(times[2], [&] {
                    if (!complex_slots) {
                        pt->SetLength(samples);
                        return pt->GetRealPackedValue();
                    }
                    pt->SetLength(slots);
                    const auto packed = pt->GetCKKSPackedValue();
                    require(packed.size() >= slots, "Decrypted plaintext is too short");
                    std::vector<double> real(samples);
                    for (uint32_t k = 0; k < samples; ++k)
                        real[k] = k < slots ? packed[k].real()
                                            : (read_conjugated ? -1 : 1) * packed[k - slots].imag();
                    return real;
                }));
            }
            timed(times[3], [&] {
                if (op == 7) {
                    for (uint32_t row = 0; row < samples; ++row) {
                        double peak = units[0][row];
                        for (uint32_t unit = 1; unit < count; ++unit) peak = std::max(peak, units[unit][row]);
                        double total = 0;
                        for (uint32_t unit = 0; unit < count; ++unit) total += std::exp(units[unit][row] - peak);
                        const double log_total = std::log(total);
                        for (uint32_t unit = 0; unit < count; ++unit) {
                            const double log_p = units[unit][row] - peak - log_total;
                            const double target = aux[unit * samples + row];
                            loss -= target * log_p;
                            units[unit][row] = (std::exp(log_p) - target) / denominator;
                        }
                    }
                }
                for (uint32_t unit = 0; unit < count; ++unit) {
                    auto& values = units[unit];
                    for (uint32_t row = 0; row < samples; ++row) {
                        double z = values[row], result = z, derivative = 1;
                        if (op == 1) { result = std::max(0.0, z); derivative = z > 0 ? 1 : 0; }
                        if (op == 2) { result = std::tanh(z); derivative = 1 - result * result; }
                        if (op == 3) {
                            result = 1 / (1 + std::exp(-std::clamp(z, -500.0, 500.0)));
                            derivative = result * (1 - result);
                        }
                        if (op == 5) result = z * aux[unit * samples + row];
                        if (op == 6) {
                            double error = z - aux[unit * samples + row];
                            loss += error * error;
                            result = 2 * error / denominator;
                        }
                        if (op == 8) {
                            const double target = aux[unit * samples + row];
                            // log(1 + e^z) - y z, written to stay finite for large |z|.
                            loss += std::max(z, 0.0) + std::log1p(std::exp(-std::abs(z))) - target * z;
                            result = (1 / (1 + std::exp(-std::clamp(z, -500.0, 500.0))) - target) / denominator;
                        }
                        require(std::isfinite(result), "Nonfinite trusted reset");
                        values[row] = result;
                        if (op <= 4) derivatives.push_back(derivative);
                    }
                    values.resize(samples);
                    values.resize(complex_slots ? 2 * slots : slots, 0.0);
                }
                return 0;
            });
            for (auto& values : units) {
                auto encoded = timed(times[4], [&] {
                    if (!complex_slots) return cc->MakeCKKSPackedPlaintext(values);
                    std::vector<std::complex<double>> packed(slots);
                    for (uint32_t k = 0; k < slots; ++k)
                        packed[k] = {values[k], (write_conjugated ? -1 : 1) * values[k + slots]};
                    return cc->MakeCKKSPackedPlaintext(packed);
                });
                auto encrypted = timed(times[5], [&] {
                    if (zeros.empty()) return cc->Encrypt(pk, encoded);
                    CT zero = std::move(zeros.front());
                    zeros.pop_front();
                    return cc->EvalAdd(zero, encoded);
                });
                outputs.push_back(timed(times[6], [&] {
                    std::ostringstream stream(std::ios::binary);
                    Serial::Serialize(encrypted, stream, SerType::BINARY);
                    return stream.str();
                }));
            }
            write<uint32_t>(0);
            for (auto value : times) write(value);
            write(loss);
            for (auto& value : outputs) frame(value);
            for (auto value : derivatives) write(value);
            std::cout.flush();
        }
    } catch (const std::exception& error) {
        // Errors carry no input values or serialized keys.
        write<uint32_t>(1);
        frame(error.what());
        std::cout.flush();
        return 1;
    }
}
