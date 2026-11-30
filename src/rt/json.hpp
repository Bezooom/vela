// Свой JSON для шапки safetensors. Без зависимостей, без исключений на горячем пути.
// Ограничение: глубина 64, числа хранятся и как double, и как исходный текст (нужны точные u64).
#pragma once

#include <cstdint>
#include <cstdlib>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace vela::rt {

struct Json {
    enum class Type : uint8_t { Null, Bool, Number, String, Array, Object };

    Type type = Type::Null;
    bool b = false;
    double num = 0.0;
    std::string raw;  // текст числа
    std::string str;  // значение строки в UTF-8
    std::vector<Json> arr;
    std::vector<std::pair<std::string, Json>> obj;

    const Json* get(std::string_view key) const;
    // Целое из текста числа. Отрицательные, дробные и экспоненциальные не проходят.
    bool as_u64(uint64_t& out) const;
};

namespace detail {

struct Parser {
    std::string_view s;
    size_t i = 0;
    std::string err;

    void ws() {
        while (i < s.size()) {
            char c = s[i];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') {
                ++i;
            } else {
                break;
            }
        }
    }

    bool fail(const char* what) {
        if (err.empty()) {
            err = std::string(what) + " at byte " + std::to_string(i);
        }
        return false;
    }

    bool literal(std::string_view word) {
        if (s.substr(i, word.size()) != word) return fail("bad literal");
        i += word.size();
        return true;
    }

    static void utf8_append(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool hex4(uint32_t& out) {
        if (i + 4 > s.size()) return fail("short \\u");
        out = 0;
        for (int k = 0; k < 4; ++k) {
            char c = s[i++];
            uint32_t d;
            if (c >= '0' && c <= '9') {
                d = static_cast<uint32_t>(c - '0');
            } else if (c >= 'a' && c <= 'f') {
                d = static_cast<uint32_t>(c - 'a' + 10);
            } else if (c >= 'A' && c <= 'F') {
                d = static_cast<uint32_t>(c - 'A' + 10);
            } else {
                return fail("bad hex");
            }
            out = (out << 4) | d;
        }
        return true;
    }

    bool string(std::string& out) {
        if (i >= s.size() || s[i] != '"') return fail("expected string");
        ++i;
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (static_cast<unsigned char>(c) < 0x20) return fail("control in string");
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (i >= s.size()) return fail("escape at end");
            char e = s[i++];
            switch (e) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = 0;
                    if (!hex4(cp)) return false;
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (i + 6 > s.size() || s[i] != '\\' || s[i + 1] != 'u') {
                            return fail("lone surrogate");
                        }
                        i += 2;
                        uint32_t lo = 0;
                        if (!hex4(lo)) return false;
                        if (lo < 0xDC00 || lo > 0xDFFF) return fail("bad surrogate pair");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        return fail("lone low surrogate");
                    }
                    utf8_append(out, cp);
                    break;
                }
                default: return fail("bad escape");
            }
        }
        return fail("unterminated string");
    }

    bool number(Json& out, std::string& raw) {
        size_t start = i;
        if (i < s.size() && s[i] == '-') ++i;
        if (i >= s.size()) return fail("bad number");
        if (s[i] == '0') {
            ++i;
        } else if (s[i] >= '1' && s[i] <= '9') {
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        } else {
            return fail("bad number start");
        }
        if (i < s.size() && s[i] == '.') {
            ++i;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("bad fraction");
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        if (i < s.size() && (s[i] == 'e' || s[i] == 'E')) {
            ++i;
            if (i < s.size() && (s[i] == '+' || s[i] == '-')) ++i;
            if (i >= s.size() || s[i] < '0' || s[i] > '9') return fail("bad exponent");
            while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        }
        raw.assign(s.substr(start, i - start));
        out.type = Json::Type::Number;
        out.num = std::strtod(std::string(raw).c_str(), nullptr);
        return true;
    }

    bool value(Json& out, int depth);
};

inline bool Parser::value(Json& out, int depth) {
    if (depth > 64) return fail("depth limit");
    ws();
    if (i >= s.size()) return fail("unexpected end");
    char c = s[i];
    if (c == '{') {
        ++i;
        out.type = Json::Type::Object;
        ws();
        if (i < s.size() && s[i] == '}') {
            ++i;
            return true;
        }
        while (true) {
            ws();
            std::string key;
            if (!string(key)) return false;
            ws();
            if (i >= s.size() || s[i] != ':') return fail("expected colon");
            ++i;
            Json v;
            if (!value(v, depth + 1)) return false;
            out.obj.emplace_back(std::move(key), std::move(v));
            ws();
            if (i >= s.size()) return fail("unterminated object");
            if (s[i] == ',') {
                ++i;
                continue;
            }
            if (s[i] == '}') {
                ++i;
                return true;
            }
            return fail("expected , or }");
        }
    }
    if (c == '[') {
        ++i;
        out.type = Json::Type::Array;
        ws();
        if (i < s.size() && s[i] == ']') {
            ++i;
            return true;
        }
        while (true) {
            Json v;
            if (!value(v, depth + 1)) return false;
            out.arr.push_back(std::move(v));
            ws();
            if (i >= s.size()) return fail("unterminated array");
            if (s[i] == ',') {
                ++i;
                continue;
            }
            if (s[i] == ']') {
                ++i;
                return true;
            }
            return fail("expected , or ]");
        }
    }
    if (c == '"') {
        out.type = Json::Type::String;
        return string(out.str);
    }
    if (c == 't') {
        out.type = Json::Type::Bool;
        out.b = true;
        return literal("true");
    }
    if (c == 'f') {
        out.type = Json::Type::Bool;
        out.b = false;
        return literal("false");
    }
    if (c == 'n') {
        out.type = Json::Type::Null;
        return literal("null");
    }
    if (c == '-' || (c >= '0' && c <= '9')) {
        return number(out, out.raw);
    }
    return fail("unexpected character");
}

}  // namespace detail

inline bool json_parse(std::string_view text, Json& out, std::string* err = nullptr) {
    detail::Parser p{text, 0, {}};
    out = Json{};
    if (!p.value(out, 0)) {
        if (err) *err = p.err;
        return false;
    }
    p.ws();
    if (p.i != text.size()) {
        if (err) *err = "trailing bytes";
        return false;
    }
    return true;
}

inline const Json* Json::get(std::string_view key) const {
    if (type != Type::Object) return nullptr;
    for (const auto& kv : obj) {
        if (kv.first == key) return &kv.second;
    }
    return nullptr;
}

inline bool Json::as_u64(uint64_t& out) const {
    if (type != Type::Number || raw.empty()) return false;
    uint64_t v = 0;
    for (char c : raw) {
        if (c < '0' || c > '9') return false;
        uint64_t d = static_cast<uint64_t>(c - '0');
        if (v > (UINT64_MAX - d) / 10) return false;
        v = v * 10 + d;
    }
    out = v;
    return true;
}

}  // namespace vela::rt
