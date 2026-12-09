// CPU-only check: g++ -std=c++20 -pthread test_prefetch.cpp -o /tmp/test-prefetch
#include "prefetch.h"
#include <atomic>
#include <cassert>
#include <string>
#include <vector>

int main() {
    std::vector<int> consumed;
    prefetch_files<int>(100, 4, [](size_t i) { return int(i); },
        [&](size_t i, int value) { assert(value == int(i)); consumed.push_back(value); });
    assert(consumed.size() == 100);
    prefetch_files<int>(0, 1, [](size_t) { return 0; }, [](size_t, int) { assert(false); });
    for (bool reader_fails : {false, true}) {
        bool caught = false;
        try {
            prefetch_files<int>(100, 1, [&](size_t i) {
                if (reader_fails && i == 3) throw std::runtime_error("reader");
                return int(i);
            }, [&](size_t i, int) {
                if (!reader_fails && i == 3) throw std::runtime_error("consumer");
            });
        } catch (const std::runtime_error& e) {
            caught = std::string(e.what()) == (reader_fails ? "reader" : "consumer");
        }
        assert(caught);
    }
    // Stop consuming while the bounded producer is blocked on a full queue.
    std::atomic<int> read = 0;
    try {
        prefetch_files<int>(100, 1, [&](size_t i) { ++read; return int(i); },
            [&](size_t, int) {
                while (read < 2) std::this_thread::yield();
                throw std::runtime_error("cancel");
            });
        assert(false);
    } catch (const std::runtime_error&) {}
    assert(read <= 2);
}
