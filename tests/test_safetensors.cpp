// Ридер safetensors: валидный файл, поиск, байты и отказы на битых шапках.
#include <rt/safetensors.hpp>

#include <unistd.h>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

using namespace vela::rt;

static int failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

namespace {

std::string write_file(const std::string& json, const std::vector<uint8_t>& data) {
    char tmpl[] = "/tmp/rt-st-XXXXXX";
    const int fd = ::mkstemp(tmpl);
    CHECK(fd >= 0);
    std::vector<uint8_t> all;
    const uint64_t n = json.size();
    for (int k = 0; k < 8; ++k) all.push_back(static_cast<uint8_t>((n >> (8 * k)) & 0xFF));
    all.insert(all.end(), json.begin(), json.end());
    all.insert(all.end(), data.begin(), data.end());
    CHECK(::write(fd, all.data(), all.size()) == static_cast<ssize_t>(all.size()));
    ::close(fd);
    return tmpl;
}

bool opens(const std::string& path, std::string& err) {
    SafeTensors st;
    const bool ok = st.open(path.c_str(), err);
    if (ok) st.close();
    return ok;
}

}  // namespace

int main() {
    {
        const std::string json =
            R"({"__metadata__":{"x":"y"},"a":{"dtype":"F32","shape":[2,3],"data_offsets":[0,24]},)"
            R"("b":{"dtype":"U8","shape":[4],"data_offsets":[24,28]}})";
        std::vector<uint8_t> data(28);
        for (int k = 0; k < 6; ++k) {
            float v = static_cast<float>(k) + 0.5f;
            std::memcpy(data.data() + 4 * k, &v, 4);
        }
        data[24] = 0xDE;
        data[27] = 0xAD;
        const std::string path = write_file(json, data);
        SafeTensors st;
        std::string err;
        CHECK(st.open(path.c_str(), err));
        CHECK(st.tensors.size() == 2);
        CHECK(st.data_bytes == 28);
        const TensorInfo* a = st.find("a");
        CHECK(a && a->dtype == DType::F32 && a->count() == 6 && a->nbytes() == 24);
        float f = 0.0f;
        std::memcpy(&f, st.data(*a) + 4 * 5, 4);
        CHECK(f == 5.5f);
        const TensorInfo* b = st.find("b");
        CHECK(b && b->dtype == DType::U8);
        CHECK(st.data(*b)[3] == 0xAD);
        CHECK(st.find("missing") == nullptr);
        st.close();
        ::unlink(path.c_str());
    }
    {
        std::string err;
        // тензор за пределами данных
        std::string p = write_file(
            R"({"a":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}})", std::vector<uint8_t>(4, 0));
        CHECK(!opens(p, err));
        CHECK(!err.empty());
        ::unlink(p.c_str());
    }
    {
        std::string err;
        // размер не сходится с shape
        std::string p = write_file(
            R"({"a":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}})", std::vector<uint8_t>(8, 0));
        CHECK(!opens(p, err));
        ::unlink(p.c_str());
    }
    {
        std::string err;
        // перекрытие
        std::string p = write_file(
            R"({"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4]},)"
            R"("b":{"dtype":"U8","shape":[4],"data_offsets":[2,6]}})",
            std::vector<uint8_t>(8, 0));
        CHECK(!opens(p, err));
        ::unlink(p.c_str());
    }
    {
        std::string err;
        // битый json
        std::string p = write_file(R"({"a":)", std::vector<uint8_t>(8, 0));
        CHECK(!opens(p, err));
        ::unlink(p.c_str());
    }
    {
        std::string err;
        // длина шапки больше файла
        char tmpl[] = "/tmp/rt-st-XXXXXX";
        const int fd = ::mkstemp(tmpl);
        CHECK(fd >= 0);
        const uint8_t raw[12] = {0xE8, 0x03, 0, 0, 0, 0, 0, 0, '{', '}', 0, 0};
        CHECK(::write(fd, raw, sizeof(raw)) == static_cast<ssize_t>(sizeof(raw)));
        ::close(fd);
        SafeTensors st;
        CHECK(!st.open(tmpl, err));
        ::unlink(tmpl);
    }
    {
        std::string err;
        // неизвестный dtype при валидных смещениях: открывается, байты не проверяются
        std::string p = write_file(
            R"({"a":{"dtype":"Q4_9","shape":[2],"data_offsets":[0,4]}})", std::vector<uint8_t>(4, 0));
        SafeTensors st;
        CHECK(st.open(p.c_str(), err));
        CHECK(st.tensors.size() == 1 && st.tensors[0].dtype == DType::Unknown);
        st.close();
        ::unlink(p.c_str());
    }
    if (failures == 0) std::printf("OK: rt safetensors\n");
    return failures == 0 ? 0 : 1;
}
