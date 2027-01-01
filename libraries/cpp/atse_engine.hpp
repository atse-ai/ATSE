// ATSE engine for C++17: one header over atse_engine.h. Link with atse_engine (the C library).
//
//   atse::Model model("model.atse", R"({"parallel": 2})");
//   auto answer = model.send(R"({"messages": [{"role": "user", "content": "Hello"}]})");
//   while (auto piece = answer.next())
//       if (piece->kind == atse::Kind::text) std::cout << piece->text << std::flush;
//
// Options, requests and results are JSON texts, to be made and read with the JSON library you already use; atse_engine.h lists
// their names. Errors are thrown as atse::Error. Written 2026-12-20, NOT TESTED.
#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "atse_engine.h"

namespace atse {

class Error : public std::runtime_error {
public:
    Error(int code, const std::string &message) : std::runtime_error(message), code(code) {}
    int code;  // ATSE_E_INVALID, ATSE_E_LICENSE, ATSE_E_BUSY or ATSE_E_ENGINE
};

namespace detail {

inline int check(int code) {
    if (code < 0) throw Error(code, atse_last_error());
    return code;
}

inline std::string take(char *text) {
    if (!text) throw Error(ATSE_E_ENGINE, atse_last_error());
    std::unique_ptr<char, void (*)(char *)> owner(text, atse_free);
    return std::string(text);
}

struct FreeModel {
    void operator()(atse_model *m) const { atse_model_free(m); }
};
struct FreeStream {
    void operator()(atse_stream *s) const { atse_stream_free(s); }
};

}  // namespace detail

// The NVIDIA cards, as a JSON list.
/// Fetch NVIDIA's cuBLAS (about 380 MB) once per user, when it is not there yet: see atse_prepare in atse_engine.h.
inline void prepare() { detail::check(atse_prepare()); }

inline std::string devices() { return detail::take(atse_devices()); }

enum class Kind { text, thinking };

struct Piece {
    Kind kind;
    std::string text;
};

// An answer on its way. Destroying it cancels the request. One thread reads; any may call cancel().
class Stream {
public:
    // The next part; nothing when the answer is complete.
    std::optional<Piece> next() { return read(-1); }

    // Also nothing when no part came within `timeout`: ended() tells which.
    std::optional<Piece> next(std::chrono::milliseconds timeout) {
        auto ms = timeout.count();
        return read(ms < 0 ? 0 : ms > INT32_MAX ? INT32_MAX : static_cast<std::int32_t>(ms));
    }

    bool ended() const { return ended_; }
    void cancel() { atse_cancel(stream_.get()); }

    // After the end, as JSON: finish_reason, usage, timings.
    std::string result() const { return detail::take(atse_result(stream_.get())); }

private:
    friend class Model;
    explicit Stream(atse_stream *s) : stream_(s) {}

    std::optional<Piece> read(std::int32_t timeout) {
        if (ended_) return std::nullopt;
        const char *text = nullptr;
        int kind = atse_next(stream_.get(), timeout, &text);
        if (kind <= ATSE_END) ended_ = true;
        detail::check(kind);
        if (kind == ATSE_TEXT) return Piece{Kind::text, text};
        if (kind == ATSE_THINKING) return Piece{Kind::thinking, text};
        return std::nullopt;
    }

    std::unique_ptr<atse_stream, detail::FreeStream> stream_;
    bool ended_ = false;
};

// A loaded model; any number of threads may use it at the same time.
class Model {
public:
    // `path` is UTF-8. Takes seconds: load once and keep the model.
    explicit Model(const std::string &path, const std::string &options = "{}") {
        if (atse_engine_abi() != ATSE_ENGINE_ABI) throw Error(ATSE_E_ENGINE, "atse_engine library and header do not match");
        atse_model *m = nullptr;
        detail::check(atse_load(path.c_str(), options.c_str(), &m));
        model_.reset(m);
    }

    std::string info() const { return detail::take(atse_info(model_.get())); }

    std::vector<std::uint32_t> tokenize(const std::string &text) const {
        std::vector<std::uint32_t> ids(text.size() + 16);
        for (;;) {
            std::int64_t n = atse_tokenize(model_.get(), text.c_str(), ids.data(), ids.size());
            if (n < 0) detail::check(static_cast<int>(n));
            bool fits = static_cast<std::size_t>(n) <= ids.size();
            ids.resize(static_cast<std::size_t>(n));
            if (fits) return ids;
        }
    }

    std::string detokenize(const std::vector<std::uint32_t> &ids) const {
        return detail::take(atse_detokenize(model_.get(), ids.data(), ids.size()));
    }

    // Start a request and return at once.
    Stream send(const std::string &request) const {
        atse_stream *s = nullptr;
        detail::check(atse_send(model_.get(), request.c_str(), &s));
        return Stream(s);
    }

private:
    std::unique_ptr<atse_model, detail::FreeModel> model_;
};

}  // namespace atse
