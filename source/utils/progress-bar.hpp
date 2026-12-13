#pragma once

#include <cstddef>
#include <iostream>
#include <string>
#include <string_view>

namespace nnet::utils {

/**
 * RAII console progress indicator for monitoring loop execution.
 */
class ProgressBar {
  public:
    ProgressBar() = default;
    explicit ProgressBar(std::size_t numIterations, std::string_view initialMessage = "", std::ostream& os = std::cout);

    ProgressBar(ProgressBar const&) = delete;
    ProgressBar(ProgressBar&&) = delete;
    ProgressBar& operator=(ProgressBar const&) = delete;
    ProgressBar& operator=(ProgressBar&&) = delete;
    ~ProgressBar() noexcept;

    void endProgressBar() noexcept;
    void printNewMessage(std::string_view message);
    void updateLastPrintedMessage(std::string_view message);
    void operator++();

    [[nodiscard]] bool isEnded() const noexcept { return mEnded; }

  private:
    [[nodiscard]] unsigned int computePercentage() const noexcept;

    std::size_t mTotalIterations{0};
    std::size_t mNumberOfTicks{0};
    bool mEnded{true};
    std::size_t mLengthOfLastPrintedMessage{0};
    std::ostream* mOut{&std::cout};
};

} // namespace nnet::utils
