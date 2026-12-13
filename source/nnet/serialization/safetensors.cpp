#include "serialization/safetensors.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <limits>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <utility>

namespace nnet::safetensors {

namespace {

constexpr std::uint64_t MAX_HEADER_BYTES = 100ULL * 1024ULL * 1024ULL; // 100 MiB (official Safetensors spec cap)

struct SpanEntry {
    std::string name;
    DType dtype;
    std::vector<std::size_t> shape;
    std::size_t begin;
    std::size_t end;
};

void writeU64LE(std::ostream& os, std::uint64_t value) {
    std::array<std::uint8_t, 8> buf{};
    for (std::size_t i = 0; i < buf.size(); ++i) {
        buf.at(i) = static_cast<std::uint8_t>((value >> (8U * i)) & 0xFFU);
    }
    os.write(reinterpret_cast<char const*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

[[nodiscard]] std::uint64_t readU64LE(std::istream& is) {
    std::array<std::uint8_t, 8> buf{};
    is.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    if (!is || is.gcount() != static_cast<std::streamsize>(buf.size())) {
        throw std::runtime_error("Safetensors: truncated header length prefix");
    }
    std::uint64_t value = 0;
    for (std::size_t i = 0; i < buf.size(); ++i) {
        value |= static_cast<std::uint64_t>(buf.at(i)) << (8U * i);
    }
    return value;
}

[[nodiscard]] std::size_t checkedProduct(std::vector<std::size_t> const& shape) {
    std::size_t total = 1;
    for (std::size_t dim : shape) {
        if (dim > 0 && total > std::numeric_limits<std::size_t>::max() / dim) {
            throw std::overflow_error("Safetensors: tensor shape product overflow");
        }
        total *= dim;
    }
    return total;
}

[[nodiscard]] std::size_t checkedByteCount(std::size_t numElements, DType dtype) {
    const std::size_t elemBytes = dtypeSizeBytes(dtype);
    if (numElements > std::numeric_limits<std::size_t>::max() / elemBytes) {
        throw std::overflow_error("Safetensors: tensor byte size overflow");
    }
    return numElements * elemBytes;
}

[[nodiscard]] std::size_t parseUnsignedSize(nlohmann::json const& node, char const* context) {
    if (!node.is_number_unsigned()) {
        throw std::runtime_error(std::string("Safetensors: expected non-negative integer for ") + context);
    }
    return node.get<std::size_t>();
}

void parseMetadataObject(nlohmann::json const& metaObj, std::map<std::string, std::string>& out) {
    if (!metaObj.is_object()) {
        throw std::runtime_error("Safetensors: '__metadata__' must be a JSON object");
    }
    for (auto it = metaObj.begin(); it != metaObj.end(); ++it) {
        if (!it.value().is_string()) {
            throw std::runtime_error("Safetensors: '__metadata__' values must be strings");
        }
        out[it.key()] = it.value().get<std::string>();
    }
}

[[nodiscard]] SpanEntry parseTensorSpan(std::string const& name, nlohmann::json const& entry) {
    if (!entry.is_object() || !entry.contains("dtype") || !entry.contains("shape") || !entry.contains("data_offsets")) {
        throw std::runtime_error("Safetensors: incomplete tensor entry '" + name + "'");
    }

    const DType dtype = dtypeFromString(entry.at("dtype").get<std::string>());

    auto const& shapeJson = entry.at("shape");
    if (!shapeJson.is_array()) {
        throw std::runtime_error("Safetensors: 'shape' must be an array for tensor '" + name + "'");
    }
    std::vector<std::size_t> shape;
    shape.reserve(shapeJson.size());
    for (auto const& dim : shapeJson) {
        shape.push_back(parseUnsignedSize(dim, "tensor shape dimension"));
    }

    auto const& offsets = entry.at("data_offsets");
    if (!offsets.is_array() || offsets.size() != 2) {
        throw std::runtime_error("Safetensors: invalid data_offsets for tensor '" + name + "'");
    }
    const std::size_t begin = parseUnsignedSize(offsets.at(0), "data_offsets[0]");
    const std::size_t end = parseUnsignedSize(offsets.at(1), "data_offsets[1]");
    if (end < begin) {
        throw std::runtime_error("Safetensors: negative byte span for tensor '" + name + "'");
    }

    const std::size_t expectedBytes = checkedByteCount(checkedProduct(shape), dtype);
    if (end - begin != expectedBytes) {
        throw std::runtime_error("Safetensors: offset span does not match shape/dtype for '" + name + "'");
    }

    return SpanEntry{
        .name = name,
        .dtype = dtype,
        .shape = std::move(shape),
        .begin = begin,
        .end = end,
    };
}

} // namespace

std::string_view dtypeToString(DType dtype) noexcept {
    switch (dtype) {
    case DType::F32:
        return "F32";
    case DType::F64:
        return "F64";
    }
    return "F64";
}

DType dtypeFromString(std::string_view name) {
    if (name == "F32") {
        return DType::F32;
    }
    if (name == "F64") {
        return DType::F64;
    }
    throw std::invalid_argument("Safetensors: unsupported dtype '" + std::string(name) + "'");
}

std::size_t dtypeSizeBytes(DType dtype) noexcept {
    switch (dtype) {
    case DType::F32:
        return 4;
    case DType::F64:
        return 8;
    }
    return 8;
}

std::size_t TensorRecord::numElements() const { return checkedProduct(shape); }

void writeSafetensors(std::ostream& os, SafetensorsFile const& file) {
    if (!os) {
        throw std::runtime_error("Safetensors: output stream is not writable");
    }

    nlohmann::json header = nlohmann::json::object();
    if (!file.metadata.empty()) {
        nlohmann::json metaJson = nlohmann::json::object();
        for (auto const& [k, v] : file.metadata) {
            metaJson[k] = v;
        }
        header["__metadata__"] = std::move(metaJson);
    }

    std::size_t runningOffset = 0;
    for (auto const& [name, tensor] : file.tensors) {
        if (name == "__metadata__") {
            throw std::invalid_argument("Safetensors: tensor name cannot be '__metadata__'");
        }
        const std::size_t expectedBytes = checkedByteCount(tensor.numElements(), tensor.dtype);
        if (tensor.bytes.size() != expectedBytes) {
            throw std::invalid_argument("Safetensors: tensor '" + name + "' byte size mismatch");
        }
        if (expectedBytes > std::numeric_limits<std::size_t>::max() - runningOffset) {
            throw std::overflow_error("Safetensors: total payload byte size overflow");
        }
        const std::size_t endOffset = runningOffset + expectedBytes;
        header[name] = nlohmann::json{
            {"dtype", std::string(dtypeToString(tensor.dtype))},
            {"shape", tensor.shape},
            {"data_offsets", nlohmann::json::array({runningOffset, endOffset})},
        };
        runningOffset = endOffset;
    }

    const std::string headerStr = header.dump();
    if (headerStr.size() > MAX_HEADER_BYTES) {
        throw std::runtime_error("Safetensors: serialized header exceeds maximum allowed size");
    }

    writeU64LE(os, static_cast<std::uint64_t>(headerStr.size()));
    os.write(headerStr.data(), static_cast<std::streamsize>(headerStr.size()));
    for (auto const& [name, tensor] : file.tensors) {
        if (!tensor.bytes.empty()) {
            os.write(reinterpret_cast<char const*>(tensor.bytes.data()),
                     static_cast<std::streamsize>(tensor.bytes.size()));
        }
    }
    if (!os) {
        throw std::runtime_error("Safetensors: write failure");
    }
}

void writeSafetensors(std::filesystem::path const& path, SafetensorsFile const& file) {
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        throw std::runtime_error("Safetensors: unable to open file for writing: " + path.string());
    }
    writeSafetensors(ofs, file);
    ofs.flush();
    if (!ofs) {
        throw std::runtime_error("Safetensors: failed flushing file: " + path.string());
    }
}

SafetensorsFile readSafetensors(std::istream& is) {
    if (!is) {
        throw std::runtime_error("Safetensors: input stream is not readable");
    }

    const std::uint64_t headerLen = readU64LE(is);
    if (headerLen == 0 || headerLen > MAX_HEADER_BYTES) {
        throw std::runtime_error("Safetensors: invalid header length");
    }

    std::string headerStr(static_cast<std::size_t>(headerLen), '\0');
    is.read(headerStr.data(), static_cast<std::streamsize>(headerLen));
    if (!is || is.gcount() != static_cast<std::streamsize>(headerLen)) {
        throw std::runtime_error("Safetensors: truncated JSON header");
    }

    nlohmann::json header;
    try {
        header = nlohmann::json::parse(headerStr);
    } catch (nlohmann::json::parse_error const& err) {
        throw std::runtime_error(std::string("Safetensors: malformed JSON header: ") + err.what());
    }
    if (!header.is_object()) {
        throw std::runtime_error("Safetensors: JSON header must be an object");
    }

    SafetensorsFile result;
    std::vector<SpanEntry> spans;
    for (auto it = header.begin(); it != header.end(); ++it) {
        if (it.key() == "__metadata__") {
            parseMetadataObject(it.value(), result.metadata);
        } else {
            spans.push_back(parseTensorSpan(it.key(), it.value()));
        }
    }

    std::ranges::sort(spans, [](SpanEntry const& a, SpanEntry const& b) { return a.begin < b.begin; });

    std::size_t expectedDataBytes = 0;
    for (auto const& span : spans) {
        if (span.begin != expectedDataBytes) {
            throw std::runtime_error("Safetensors: overlapping or non-contiguous tensor offsets");
        }
        expectedDataBytes = span.end;
    }

    std::vector<std::byte> payload(expectedDataBytes);
    if (expectedDataBytes > 0) {
        is.read(reinterpret_cast<char*>(payload.data()), static_cast<std::streamsize>(expectedDataBytes));
        if (!is || is.gcount() != static_cast<std::streamsize>(expectedDataBytes)) {
            throw std::runtime_error("Safetensors: truncated tensor payload");
        }
    }

    if (is.peek() != std::char_traits<char>::eof()) {
        throw std::runtime_error("Safetensors: unexpected trailing bytes past tensor payload");
    }

    for (auto const& span : spans) {
        TensorRecord record;
        record.dtype = span.dtype;
        record.shape = span.shape;
        record.bytes.assign(payload.begin() + static_cast<std::ptrdiff_t>(span.begin),
                            payload.begin() + static_cast<std::ptrdiff_t>(span.end));
        result.tensors.emplace(span.name, std::move(record));
    }

    return result;
}

SafetensorsFile readSafetensors(std::filesystem::path const& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        throw std::runtime_error("Safetensors: unable to open file for reading: " + path.string());
    }
    return readSafetensors(ifs);
}

} // namespace nnet::safetensors
