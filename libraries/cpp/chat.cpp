// chat model.atse
#include <iostream>

#include "atse_engine.hpp"

int main(int argc, char **argv) try {
    if (argc < 2) return std::cerr << "which model file?\n", 2;
    atse::Model model(argv[1]);
    auto answer = model.send(R"({"messages": [{"role": "user", "content": "Why is the sky blue?"}], "max_tokens": 500, "thinking": false})");
    while (auto piece = answer.next())
        if (piece->kind == atse::Kind::text) std::cout << piece->text << std::flush;
    std::cout << "\n" << answer.result() << "\n";
} catch (const atse::Error &e) {
    std::cerr << e.what() << "\n";
    return 1;
}
