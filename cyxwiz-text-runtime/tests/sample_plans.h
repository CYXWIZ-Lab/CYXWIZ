#pragma once

#include <string>

// A plan with every part the text can say, for the tests of what is refused.
inline const std::string kFullPlan =
    "text plan 1: vocabulary 7, scores v9 of 7, longest text 16, caches 2\n"
    "v0 [8] = tokens tok, 7 rows, zeros for token 3\n"
    "v1 [8] = v0 + position rows pos, 16 rows\n"
    "v2 [8] = layer norm(v1) eps 9.99999975e-06 gain n.g shift n.s\n"
    "v3 [8] = attention(v2) cache 0, heads 4, key heads 2, head width 2, scale 0.707106769, q a.q bias a.qb, k a.k bias a.kb, "
    "v a.v bias a.vb, out a.o bias a.ob, gains a.qg a.kg eps 9.99999997e-07, rotary 2 base 10000, soft cap 50, "
    "distance slopes 0.5 0.25 0.125 0.0625, window 5\n"
    "v4 [8] = v1 + v3\n"
    "v5 [8] = attention(v4) cache 1, heads 2, key heads 2, head width 4, scale 0.5, q b.q, k b.k, v b.v, out b.o\n"
    "v6 [8] = v4 * v5\n"
    "v7 [8] = elu(v6, 0.5)\n"
    "v8 [8] = v7 + row 2 of rows\n"
    "v9 [7] = linear(v8) head bias head.b\n"
    "weight a.k [4, 8]\n"
    "weight a.kb [4]\n"
    "weight a.kg [2]\n"
    "weight a.o [8, 8]\n"
    "weight a.ob [8]\n"
    "weight a.q [8, 8]\n"
    "weight a.qb [8]\n"
    "weight a.qg [2]\n"
    "weight a.v [4, 8]\n"
    "weight a.vb [4]\n"
    "weight b.k [8, 8]\n"
    "weight b.o [8, 8]\n"
    "weight b.q [8, 8]\n"
    "weight b.v [8, 8]\n"
    "weight head [7, 8]\n"
    "weight head.b [7]\n"
    "weight n.g [8]\n"
    "weight n.s [8]\n"
    "weight pos [16, 8]\n"
    "weight rows [3, 8]\n"
    "weight tok [7, 8]\n";

// Sine positions, a norm without its mean taken off, a tied output.
inline const std::string kSmallPlan =
    "text plan 1: vocabulary 5, scores v3 of 5, longest text 32, caches 0\n"
    "v0 [4] = tokens tok, 5 rows\n"
    "v1 [4] = v0 + sine positions, up to 32\n"
    "v2 [4] = rms norm(v1) eps 0.00100000005 gain g\n"
    "v3 [5] = linear(v2) tok\n"
    "weight g [4]\n"
    "weight tok [5, 4]\n";
