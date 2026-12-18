#pragma once

#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <vector>

/**
 * The code points of `s`, or nothing when `s` is not well-formed UTF-8 by the Unicode Standard's table 3-7, which
 * refuses overlong forms, surrogates and code points past U+10FFFF as Python's and Rust's decoders do.
 */
std::optional<std::vector<uint32_t>> decode_utf8(const std::string & s);

/** The UTF-8 of `code_points`, each of which is a Unicode scalar value. */
std::string encode_utf8(const std::vector<uint32_t> & code_points);

/**
 * `s` with every ill-formed sequence replaced by U+FFFD, one for each maximal subpart, as Rust's
 * String::from_utf8_lossy() and Python's errors="replace" replace them.
 */
std::string replace_invalid_utf8(const std::string & s);

/**
 * Opens `path`, given as UTF-8, in `mode` in this binary's C runtime. On Windows, std::fopen reads the path in the
 * system code page, and ggml_fopen() opens in ggml's C runtime when ggml is a shared library, whose FILE * cannot be
 * read or closed here when the C runtime is linked statically.
 */
FILE * open_file(const std::string & path, const char * mode);
