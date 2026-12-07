// Minimal JSON value + parser/serializer for the engine socket protocol.
#pragma once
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
  const std::string& s_;
  size_t i_ = 0;
  void ws() {
    while (i_ < s_.size() && (s_[i_] == ' ' || s_[i_] == '\n' || s_[i_] == '\r' || s_[i_] == '\t')) i_++;
  }
  char peek() {
    ws();
    if (i_ >= s_.size()) throw std::runtime_error("json: unexpected end");
    return s_[i_];
  }
  JVal val() {
    char c = peek();
    JVal v;
    if (c == '{') {
      v.t = JVal::OBJ;
      i_++;
      if (peek() == '}') {
        i_++;
        return v;
      }
      while (true) {
        std::string k = str();
        if (peek() != ':') throw std::runtime_error("json: expected :");
        i_++;
        v.o[k] = val();
        char d = peek();
        i_++;
        if (d == '}') break;
        if (d != ',') throw std::runtime_error("json: expected , or }");
      }
    } else if (c == '[') {
      v.t = JVal::ARR;
      i_++;
      if (peek() == ']') {
        i_++;
        return v;
      }
      while (true) {
        v.a.push_back(val());
        char d = peek();
        i_++;
        if (d == ']') break;
        if (d != ',') throw std::runtime_error("json: expected , or ]");
      }
    } else if (c == '"') {
      v.t = JVal::STR;
      v.s = str();
    } else if (c == 't' || c == 'f') {
      v.t = JVal::BOOL;
      v.b = c == 't';
      i_ += v.b ? 4 : 5;
    } else if (c == 'n') {
      i_ += 4;
    } else {
      v.t = JVal::NUM;
      size_t j = i_;
      while (i_ < s_.size() && (isdigit((unsigned char)s_[i_]) || strchr("+-.eE", s_[i_]))) i_++;
      v.n = strtod(s_.c_str() + j, nullptr);
    }
    return v;
  }
  std::string str() {
    if (peek() != '"') throw std::runtime_error("json: expected string");
    i_++;
    std::string out;
    while (i_ < s_.size() && s_[i_] != '"') {
      char c = s_[i_++];
      if (c != '\\') {
        out += c;
        continue;
      }
      char e = s_[i_++];
      switch (e) {
        case 'n': out += '\n'; break;
        case 't': out += '\t'; break;
        case 'r': out += '\r'; break;
        case 'b': out += '\b'; break;
        case 'f': out += '\f'; break;
        case 'u': {
          unsigned cp = std::stoul(s_.substr(i_, 4), nullptr, 16);
          i_ += 4;
          if (cp < 0x80) out += (char)cp;
          else if (cp < 0x800) out += (char)(0xC0 | (cp >> 6)), out += (char)(0x80 | (cp & 0x3F));
          else out += (char)(0xE0 | (cp >> 12)), out += (char)(0x80 | ((cp >> 6) & 0x3F)), out += (char)(0x80 | (cp & 0x3F));
          break;
        }
        default: out += e;
      }
    }
    i_++;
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
