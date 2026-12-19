// Host tests for src/json.h, the Spark engine's JSON parser (socket lines, config.json, safetensors headers).
//   g++ -std=c++17 -O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Isrc tools/json_test.cpp
//     -o build/json_test && build/json_test       (from backends/cuda/engine; CI: checks.yml spark-host)
// 19 Dec 2026: the parser stepped its index past the end of an unterminated string or escape and only failed later
// (or, for a misspelt literal or a short \u escape, accepted the text). Every malformed text below must throw, every
// prefix of a valid text must throw, and valid texts must keep their values.
#include <cstdio>
#include <string>
#include "../src/json.h"

static int fails = 0, total = 0;

static JVal parse(const std::string& s) { return JParse(s).parse(); }
static void accept(const std::string& s) {
  total++;
  try { parse(s); }
  catch (std::exception& e) { fails++; printf("FAIL: rejected %s: %s\n", s.substr(0, 40).c_str(), e.what()); }
}
static void reject(const std::string& s) {
  total++;
  try { parse(s); fails++; printf("FAIL: accepted %s\n", s.substr(0, 40).c_str()); }
  catch (std::exception&) {}
}
template <class T> static void eq(const char* what, T got, T want) {
  total++;
  if (!(got == want)) { fails++; printf("FAIL: %s\n", what); }
}

int main() {
  // Unterminated strings and escapes, at the top level and inside containers.
  for (auto s : {"\"abc", "\"abc\\", "[\"abc", "{\"a\":\"abc", "{\"a", "{\"a\\", "\"\\u", "\"\\u12", "\"\\u12\"",
                 "\"\\uD83D", "\"\\uD83D\\u", "\"\\uD83D\\uDE0\""})
    reject(s);
  // Bad escapes, raw control characters, surrogates.
  for (auto s : {"\"\\x\"", "\"\\uZZZZ\"", "\"\\u12G4\"", "\"a\nb\"", "\"a\tb\"", "\"\\uDE00\"", "\"\\uD83D\"",
                 "\"\\uD83Dx\"", "\"\\uD83D\\u0041\""})
    reject(s);
  // Literals and numbers.
  for (auto s : {"t", "tru", "[t]", "{\"a\":txyz}", "nul", "nulll", "fals", "+1", "01", "-", "1.", ".5", "1e", "1e+",
                 "--1", "0x10", "1.5.2", "[1,", "[1,]", "{\"a\":1,}", "{\"a\" 1}", "[1 2]", "", "   "})
    reject(s);
  // Too deep.
  reject(std::string(300, '[') + std::string(300, ']'));
  accept(std::string(200, '[') + std::string(200, ']'));

  // Valid texts and their values.
  for (auto s : {"0", "-0", "1", "-1", "10", "1.5", "-0.25", "1e5", "1E+5", "1e-5", "0.0", "true", "false", "null",
                 "\"\"", "[]", "{}", " [ 1 , 2 ] ", "{\"a\":[1,{\"b\":null}],\"c\":\"d\"}", "\"\\/\\\"\\\\\""})
    accept(s);
  eq("number", parse("-12.5e2").n, -1250.0);
  eq("int", parse("{\"op\":\"gen\",\"max\":512}")["max"].i(), 512L);
  eq("op", parse("{\"op\":\"gen\",\"max\":512}")["op"].s, std::string("gen"));
  eq("bool", parse("[true,false]").a[1].b, false);
  eq("null", (int)parse("null").t, (int)JVal::NUL);
  eq("escapes", parse("\"a\\n\\t\\r\\b\\f\\/\\\"\\\\z\"").s, std::string("a\n\t\r\b\f/\"\\z"));
  eq("bmp", parse("\"\\u00e9\\u20AC\"").s, std::string("\xc3\xa9\xe2\x82\xac"));
  eq("astral (UTF-8, not CESU-8)", parse("\"\\uD83D\\uDE00\"").s, std::string("\xf0\x9f\x98\x80"));
  eq("raw UTF-8 kept", parse("\"\xc3\xa9\"").s, std::string("\xc3\xa9"));
  eq("duplicate key: last wins", parse("{\"a\":1,\"a\":2}")["a"].i(), 2L);

  // Every proper prefix of a valid text must throw (no step past the end), every one under ASan / UBSan.
  const std::string full =
      "{\"op\":\"gen\",\"id\":\"r-1\",\"ids\":[1,22,333],\"t\":0.7,\"stop\":[\"\\n\\n\",\"\\u00e9\\uD83D\\uDE00\"],"
      "\"x\":{\"y\":[true,false,null,-1.5e-3]},\"embeds_file\":\"/tmp/a b\"}";
  accept(full);
  for (size_t n = 0; n < full.size(); n++) reject(full.substr(0, n));

  // jstr round trip.
  const std::string raw = std::string("q\"\\\n\x01z\xc3\xa9");
  eq("jstr round trip", parse(jstr(raw)).s, raw);

  printf("json_test: %d/%d ok\n", total - fails, total);
  return fails ? 1 : 0;
}
