#pragma once

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>

// One reader owns OpenFHE's context registry. Only the caller touches CUDA.
// The queue bounds additional host memory; cancellation joins before returning,
// so callers may safely remove source files even when reading/loading fails.
template<class T, class Read, class Consume>
void prefetch_files(size_t count, size_t capacity, Read read, Consume consume) {
    if (!capacity) throw std::invalid_argument("Prefetch capacity must be positive");
    std::mutex mutex;
    std::condition_variable changed;
    std::deque<T> queue;
    std::exception_ptr error;
    bool cancelled = false, done = false;
    std::thread producer([&] {
        try {
            for (size_t i = 0; i < count; ++i) {
                {
                    std::unique_lock lock(mutex);
                    changed.wait(lock, [&] { return cancelled || queue.size() < capacity; });
                    if (cancelled) break;
                }
                auto value = read(i);
                {
                    std::lock_guard lock(mutex);
                    if (cancelled) break;
                    queue.push_back(std::move(value));
                }
                changed.notify_all();
            }
        } catch (...) {
            std::lock_guard lock(mutex);
            error = std::current_exception();
        }
        {
            std::lock_guard lock(mutex);
            done = true;
        }
        changed.notify_all();
    });
    try {
        for (size_t i = 0; i < count; ++i) {
            std::optional<T> value;
            {
                std::unique_lock lock(mutex);
                changed.wait(lock, [&] { return done || !queue.empty(); });
                if (error) std::rethrow_exception(error);
                if (queue.empty()) throw std::runtime_error("Prefetch ended early");
                value.emplace(std::move(queue.front()));
                queue.pop_front();
            }
            changed.notify_all();
            consume(i, std::move(*value));
        }
    } catch (...) {
        {
            std::lock_guard lock(mutex);
            cancelled = true;
        }
        changed.notify_all();
        producer.join();
        throw;
    }
    producer.join();
}
