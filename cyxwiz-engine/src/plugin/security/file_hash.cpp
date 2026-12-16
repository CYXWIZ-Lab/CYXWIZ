#include "file_hash.h"

// TweetNaCl is plain C
extern "C" {
#include "tweetnacl.h"
}

// TweetNaCl requires a randombytes() implementation.
// We only use hashing (crypto_hash), never key generation,
// but the symbol must exist to satisfy the linker.
#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#pragma comment(lib, "bcrypt.lib")
extern "C" void randombytes(unsigned char* buf, unsigned long long len) {
    BCryptGenRandom(nullptr, buf, static_cast<ULONG>(len), BCRYPT_USE_SYSTEM_PREFERRED_RNG);
}
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
extern "C" void randombytes(unsigned char* buf, unsigned long long len) {
    int fd = open("/dev/urandom", O_RDONLY);
    if (fd < 0) return;
    while (len > 0) {  // a short read leaves the rest unfilled: read again; stop on an error
        const ssize_t got = read(fd, buf, (size_t)len);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) break;
        buf += got;
        len -= (unsigned long long)got;
    }
    close(fd);
}
#endif

#include <fstream>

namespace cyxwiz::plugin::security {

std::vector<uint8_t> HashFile(const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f.is_open()) return {};

    // Read entire file
    f.seekg(0, std::ios::end);
    auto size = f.tellg();
    f.seekg(0, std::ios::beg);

    std::vector<uint8_t> data(static_cast<size_t>(size));
    f.read(reinterpret_cast<char*>(data.data()), size);

    // SHA-512
    std::vector<uint8_t> hash(64);
    crypto_hash(hash.data(), data.data(), data.size());
    return hash;
}

std::string ToHex(const uint8_t* data, size_t len) {
    static const char hex_chars[] = "0123456789abcdef";
    std::string result;
    result.reserve(len * 2);
    for (size_t i = 0; i < len; ++i) {
        result.push_back(hex_chars[(data[i] >> 4) & 0x0F]);
        result.push_back(hex_chars[data[i] & 0x0F]);
    }
    return result;
}

} // namespace cyxwiz::plugin::security
