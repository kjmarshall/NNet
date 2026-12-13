#pragma once

#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace nnet::utils {

[[nodiscard]] inline std::vector<std::string> split(std::string_view input, char delimiter) {
    std::vector<std::string> tokens;
    std::string token;
    std::istringstream tokenStream{std::string(input)};
    while (std::getline(tokenStream, token, delimiter)) {
        tokens.emplace_back(std::move(token));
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
