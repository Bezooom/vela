// Свой JSON-парсер: значения, escapes, точные u64 и отказы на битом вводе.
#include <rt/json.hpp>

#include <cstdio>
#include <string>

using namespace vela::rt;

static int failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);      \
            ++failures;                                                      \
        }                                                                    \
    } while (0)

static Json parse_ok(const std::string& text) {
    Json j;
    std::string err;
    const bool ok = json_parse(text, j, &err);
    if (!ok) std::printf("unexpected parse error: %s\n", err.c_str());
    CHECK(ok);
    return j;
}

static void parse_fails(const std::string& text) {
    Json j;
    std::string err;
    const bool ok = json_parse(text, j, &err);
    CHECK(!ok);
    CHECK(!err.empty());
}

int main() {
    {
        Json j = parse_ok(R"({"a":[1,2],"b":"x\u00e9","c":true,"d":null,"e":-2.5e3})");
        CHECK(j.type == Json::Type::Object);
        const Json* a = j.get("a");
        CHECK(a && a->type == Json::Type::Array && a->arr.size() == 2);
        uint64_t v = 0;
        CHECK(a->arr[1].as_u64(v) && v == 2);
        const Json* b = j.get("b");
        CHECK(b && b->str == std::string("x\xc3\xa9"));
        const Json* c = j.get("c");
        CHECK(c && c->type == Json::Type::Bool && c->b);
        const Json* d = j.get("d");
        CHECK(d && d->type == Json::Type::Null);
        const Json* e = j.get("e");
        CHECK(e && e->num == -2500.0);
        uint64_t no = 0;
        CHECK(!e->as_u64(no));
    }
    {
        Json j = parse_ok(R"({"n":19526019168,"b":0})");
        uint64_t v = 0;
        CHECK(j.get("n")->as_u64(v) && v == 19526019168ull);
        CHECK(j.get("b")->as_u64(v) && v == 0);
    }
    {
        // surrogate pair -> utf8 4 байта
        Json j = parse_ok(R"("\ud83d\ude00")");
        CHECK(j.str.size() == 4);
    }
    parse_fails("{\"a\":1,}");
    parse_fails("{\"a\" 1}");
    parse_fails("[1,2");
    parse_fails("tru");
    parse_fails("\"abc");
    parse_fails("\"\\q\"");
    parse_fails("\"\\ud800\"");
    parse_fails("01");
    parse_fails("1 2");
    parse_fails(std::string(80, '[') + std::string(80, ']'));
    parse_fails("");
    {
        // строка с control-байтом недопустима
        std::string bad = "\"a";
        bad.push_back('\x01');
        bad.push_back('"');
        parse_fails(bad);
    }
    if (failures == 0) std::printf("OK: rt json\n");
    return failures == 0 ? 0 : 1;
}
