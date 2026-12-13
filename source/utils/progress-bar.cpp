#include "utils/progress-bar.hpp"

#include <algorithm>
#include <iomanip>
#include <sstream>
#include <stdexcept>

namespace nnet::utils {

namespace {

constexpr int PROGRESS_BAR_LENGTH = 55;
constexpr double BIN_SIZE_PERCENTAGE = 100.0 / static_cast<double>(PROGRESS_BAR_LENGTH);

[[nodiscard]] std::string generateProgressBar(unsigned int percentage) {
    const int progress = static_cast<int>(static_cast<double>(percentage) / BIN_SIZE_PERCENTAGE);
    std::ostringstream ss;
    ss << ' ' << std::setw(3) << std::right << percentage << "% ";
    std::string bar = "[" + std::string(PROGRESS_BAR_LENGTH - 2, ' ') + "]";

    const auto numberOfSymbols = static_cast<std::size_t>(std::clamp(progress - 1, 0, PROGRESS_BAR_LENGTH - 2));
    bar.replace(1, numberOfSymbols, std::string(numberOfSymbols, '|'));

    ss << bar;
    return ss.str();
}

} // namespace

ProgressBar::ProgressBar(std::size_t numIterations, std::string_view initialMessage, std::ostream& os)
    : mTotalIterations(numIterations), mEnded(false), mLengthOfLastPrintedMessage(initialMessage.size()), mOut(&os) {
    (*mOut) << initialMessage << '\n';
    (*mOut) << generateProgressBar(computePercentage()) << '\r' << std::flush;
}

ProgressBar::~ProgressBar() noexcept { endProgressBar(); }

unsigned int ProgressBar::computePercentage() const noexcept {
    if (mTotalIterations == 0) {
        return 100U;
    }
    const double ratio = static_cast<double>(mNumberOfTicks) * 100.0 / static_cast<double>(mTotalIterations);
    return static_cast<unsigned int>(std::clamp(ratio, 0.0, 100.0));
}

void ProgressBar::operator++() {
    if (mEnded) {
        throw std::runtime_error("Attempted to use progress bar after having terminated it");
    }

    mNumberOfTicks = std::min(mTotalIterations, mNumberOfTicks + 1);
    (*mOut) << generateProgressBar(computePercentage()) << '\r' << std::flush;
}

void ProgressBar::printNewMessage(std::string_view message) {
    if (mEnded) {
        throw std::runtime_error("Attempted to use progress bar after having terminated it");
    }

    (*mOut) << '\r' << std::left << std::setw(PROGRESS_BAR_LENGTH + 6) << message << '\n';
    mLengthOfLastPrintedMessage = message.size();
    (*mOut) << generateProgressBar(computePercentage()) << '\r' << std::flush;
}

void ProgressBar::updateLastPrintedMessage(std::string_view message) {
    if (mEnded) {
        throw std::runtime_error("Attempted to use progress bar after having terminated it");
    }

    (*mOut) << "\r\033[F" << std::left << std::setw(static_cast<int>(mLengthOfLastPrintedMessage)) << message << '\n';
    mLengthOfLastPrintedMessage = message.size();
}

void ProgressBar::endProgressBar() noexcept {
    if (!mEnded && mOut != nullptr) {
        try {
            (*mOut) << "\n\n";
        } catch (...) { // NOLINT(bugprone-empty-catch)
            // Destructors must never propagate stream exceptions.
        }
    }
    mEnded = true;
}

} // namespace nnet::utils
