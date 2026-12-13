#pragma once

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace nnet::utils {

[[nodiscard]] inline std::vector<std::string> split(std::string_view input, char delimiter) {
    std::vector<std::string> tokens;
    if (input.empty()) {
        return tokens;
    }
    std::size_t start = 0;
    while (true) {
        const std::size_t pos = input.find(delimiter, start);
        if (pos == std::string_view::npos) {
            tokens.emplace_back(input.substr(start));
            break;
        }
        tokens.emplace_back(input.substr(start, pos - start));
        start = pos + 1;
    }
    return tokens;
}

[[nodiscard]] inline std::string trim(std::string_view input) {
    constexpr std::string_view whitespace = " \t\r\n";
    const auto first = input.find_first_not_of(whitespace);
    if (first == std::string_view::npos) {
        return {};
    }
    const auto last = input.find_last_not_of(whitespace);
    return std::string(input.substr(first, last - first + 1));
}

} // namespace nnet::utils
