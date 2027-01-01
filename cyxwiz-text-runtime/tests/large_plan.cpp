#include "large_plan.h"

std::string LargePlan(int layers, int width, int vocabulary) {
    const std::string w = std::to_string(width);
    const std::string twice = std::to_string(2 * width);
    const std::string half = std::to_string(width / 2);
    std::string lines = "v0 [" + w + "] = tokens t, " + std::to_string(vocabulary) + " rows\n";
    std::string weights;
    int value = 0;
    const auto add = [&](const std::string& size, const std::string& what) {
        lines += "v" + std::to_string(++value) + " [" + size + "] = " + what + "\n";
        return "v" + std::to_string(value);
    };
    std::string x = "v0";
    for (int layer = 0; layer < layers; ++layer) {
        const std::string name = "l" + std::to_string(100 + layer);
        std::string y = add(w, "rms norm(" + x + ") eps 9.99999975e-06 gain " + name + ".a");
        y = add(w, "attention(" + y + ") cache " + std::to_string(layer) + ", heads 8, key heads 4, head width " +
                       std::to_string(width / 8) + ", scale 0.125, q " + name + ".q, k " + name + ".k, v " + name + ".v, out " + name +
                       ".o, rotary " + std::to_string(width / 8) + " base 10000");
        x = add(w, x + " + " + y);
        y = add(w, "rms norm(" + x + ") eps 9.99999975e-06 gain " + name + ".b");
        const std::string gate = add(twice, "linear(" + y + ") " + name + ".g");
        const std::string up = add(twice, "linear(" + y + ") " + name + ".u");
        y = add(w, "linear(" + add(twice, add(twice, "silu(" + gate + ")") + " * " + up) + ") " + name + ".w");
        x = add(w, x + " + " + y);
        weights += "weight " + name + ".a [" + w + "]\nweight " + name + ".b [" + w + "]\nweight " + name + ".g [" + twice + ", " + w +
                   "]\nweight " + name + ".k [" + half + ", " + w + "]\nweight " + name + ".o [" + w + ", " + w + "]\nweight " + name +
                   ".q [" + w + ", " + w + "]\nweight " + name + ".u [" + twice + ", " + w + "]\nweight " + name + ".v [" + half + ", " +
                   w + "]\nweight " + name + ".w [" + w + ", " + twice + "]\n";
    }
    add(std::to_string(vocabulary), "linear(" + x + ") t");
    return "text plan 1: vocabulary " + std::to_string(vocabulary) + ", scores v" + std::to_string(value) + " of " +
           std::to_string(vocabulary) + ", longest text any, caches " + std::to_string(layers) + "\n" + lines + weights + "weight t [" +
           std::to_string(vocabulary) + ", " + w + "]\n";
}
