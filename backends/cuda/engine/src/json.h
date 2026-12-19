// Minimal JSON value + parser/serializer for the engine socket protocol.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

struct JVal {
  enum T { NUL, NUM, STR, ARR, OBJ, BOOL } t = NUL;
  double n = 0;
  bool b = false;
  std::string s;
  std::vector<JVal> a;
  std::map<std::string, JVal> o;
  bool has(const std::string& k) const { return t == OBJ && o.count(k); }
  const JVal& operator[](const std::string& k) const {
    static JVal nul;
    auto it = o.find(k);
    return it == o.end() ? nul : it->second;
  }
  long i(long d = 0) const { return t == NUM ? (long)n : t == BOOL ? (long)b : d; }
  double f(double d = 0) const { return t == NUM ? n : d; }
};

class JParse {
 public:
  explicit JParse(const std::string& s) : s_(s) {}
  JVal parse() {
    JVal v = val();
    ws();
    if (i_ != s_.size()) throw std::runtime_error("json: trailing data");
    return v;
  }

 private:
  // Strict RFC 8259 syntax (19 Dec 2026). Every read is bounds-checked: an unterminated string or escape, a short
  // or non-hex \u escape, a misspelt literal and a malformed number now throw instead of stepping the index past the
  // end of the text (the old parser relied on std::string's terminator and its callers' trailing-data check). Valid
  // texts parse to the same values as before, except escaped astral characters (😀), which now decode to
  // UTF-8 instead of CESU-8. tools/json_test.cc covers it.
  const std::string& s_;
  size_t i_ = 0;
  int depth_ = 0;
  [[noreturn]] static void fail(const char* m) { throw std::runtime_error(std::string("json: ") + m); }
  void ws() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) i_++;
  }
  char peek() {
    ws();
    if (i_ >= s_.size()) fail("unexpected end");
    return s_[i_];
  }
  void lit(const char* w) {
    size_t n = strlen(w);
    if (s_.compare(i_, n, w) != 0) fail("bad literal");
    i_ += n;
  }
  static bool digit(char c) { return c >= '0' && c <= '9'; }
  void num(JVal& v) {
    size_t j = i_;
    if (i_ < s_.size() && s_[i_] == '-') i_++;
    if (i_ >= s_.size() || !digit(s_[i_])) fail("bad number");
    if (s_[i_] == '0') i_++;
    else while (i_ < s_.size() && digit(s_[i_])) i_++;
    if (i_ < s_.size() && s_[i_] == '.') {
      i_++;
      if (i_ >= s_.size() || !digit(s_[i_])) fail("bad number");
      while (i_ < s_.size() && digit(s_[i_])) i_++;
    }
    if (i_ < s_.size() && (s_[i_] == 'e' || s_[i_] == 'E')) {
      i_++;
      if (i_ < s_.size() && (s_[i_] == '+' || s_[i_] == '-')) i_++;
      if (i_ >= s_.size() || !digit(s_[i_])) fail("bad number");
      while (i_ < s_.size() && digit(s_[i_])) i_++;
    }
    v.t = JVal::NUM;
    v.n = strtod(s_.substr(j, i_ - j).c_str(), nullptr);
  }
  JVal val() {
    char c = peek();
    JVal v;
    if (c == '{' || c == '[') {
      if (++depth_ > 256) fail("nesting too deep");
      i_++;
      const char close = c == '{' ? '}' : ']';
      v.t = c == '{' ? JVal::OBJ : JVal::ARR;
      if (peek() == close) {
        i_++;
      } else {
        while (true) {
          if (c == '{') {
            std::string k = str();
            if (peek() != ':') fail("expected :");
            i_++;
            v.o[k] = val();
          } else {
            v.a.push_back(val());
          }
          char d = peek();
          i_++;
          if (d == close) break;
          if (d != ',') fail(c == '{' ? "expected , or }" : "expected , or ]");
        }
      }
      depth_--;
    } else if (c == '"') {
      v.t = JVal::STR;
      v.s = str();
    } else if (c == 't') {
      lit("true");
      v.t = JVal::BOOL;
      v.b = true;
    } else if (c == 'f') {
      lit("false");
      v.t = JVal::BOOL;
    } else if (c == 'n') {
      lit("null");
    } else {
      num(v);
    }
    return v;
  }
  unsigned hex4() {
    if (s_.size() - i_ < 4) fail("short \\u escape");
    unsigned cp = 0;
    for (int k = 0; k < 4; k++) {
      char h = s_[i_++];
      cp <<= 4;
      if (h >= '0' && h <= '9') cp |= h - '0';
      else if (h >= 'a' && h <= 'f') cp |= h - 'a' + 10;
      else if (h >= 'A' && h <= 'F') cp |= h - 'A' + 10;
      else fail("bad \\u escape");
    }
    return cp;
  }
  static void utf8(std::string& out, unsigned cp) {
    if (cp < 0x80) out += (char)cp;
    else if (cp < 0x800) out += (char)(0xC0 | (cp >> 6)), out += (char)(0x80 | (cp & 0x3F));
    else if (cp < 0x10000)
      out += (char)(0xE0 | (cp >> 12)), out += (char)(0x80 | ((cp >> 6) & 0x3F)), out += (char)(0x80 | (cp & 0x3F));
    else
      out += (char)(0xF0 | (cp >> 18)), out += (char)(0x80 | ((cp >> 12) & 0x3F)),
          out += (char)(0x80 | ((cp >> 6) & 0x3F)), out += (char)(0x80 | (cp & 0x3F));
  }
  std::string str() {
    if (peek() != '"') fail("expected string");
    i_++;
    std::string out;
    while (true) {
      if (i_ >= s_.size()) fail("unterminated string");
      char c = s_[i_++];
      if (c == '"') break;
      if ((unsigned char)c < 0x20) fail("control character in string");
      if (c != '\\') {
        out += c;
        continue;
      }
      if (i_ >= s_.size()) fail("unterminated escape");
      char e = s_[i_++];
      switch (e) {
        case '"': case '\\': case '/': out += e; break;
        case 'n': out += '\n'; break;
        case 't': out += '\t'; break;
        case 'r': out += '\r'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'u': {
          unsigned cp = hex4();
          if (cp >= 0xD800 && cp < 0xDC00) {
            if (s_.size() - i_ < 6 || s_[i_] != '\\' || s_[i_ + 1] != 'u') fail("lone high surrogate");
            i_ += 2;
            unsigned lo = hex4();
            if (lo < 0xDC00 || lo >= 0xE000) fail("bad low surrogate");
            cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
          } else if (cp >= 0xDC00 && cp < 0xE000) {
            fail("lone low surrogate");
          }
          utf8(out, cp);
          break;
        }
        default: fail("bad escape");
      }
    }
    return out;
  }
};

static inline std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\', o += c;
    else if (c == '\n') o += "\\n";
    else if ((unsigned char)c < 0x20) {
      char b[8];
      snprintf(b, sizeof b, "\\u%04x", c);
      o += b;
    } else o += c;
  }
  return o + "\"";
}
