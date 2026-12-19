// The program the example plugin starts. It counts the primes up to the
// number it is given and writes the count to result.txt in its working
// folder, which is the data folder the Engine keeps for it. What it prints
// goes to output.log there.
#include <cstdlib>
#include <fstream>
#include <iostream>

int main(int argc, char** argv) {
    const long limit = argc > 1 ? std::strtol(argv[1], nullptr, 10) : 0;
    if (limit < 2) {
        std::cerr << "usage: count_primes <a number from 2>\n";
        return 2;
    }
    long count = 0;
    for (long n = 2; n <= limit; ++n) {
        bool prime = true;
        for (long d = 2; d <= n / d; ++d) {
            if (n % d == 0) {
                prime = false;
                break;
            }
        }
        if (prime) ++count;
    }
    std::ofstream("result.txt") << count << "\n";
    std::cout << count << " primes up to " << limit << "\n";
    return 0;
}
