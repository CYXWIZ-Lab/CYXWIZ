#pragma once

namespace cyxwiz::code_export {

// Portable split assignment and epoch ordering shared by CSV and audio exports.
// The split's seed controls membership independently of the loader's seed.
inline constexpr char kPythonPartition[] = R"PY(

REGRESSION = CONFIG.get("task") == "regression"
_MASK = (1 << 64) - 1
_GOLDEN = 0x9E3779B97F4A7C15


def _mix(x):
    x &= _MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK
    return x ^ (x >> 31)


def _split_words(seed):
    # std::mt19937_64 as used by SplitAssigner. NumPy's MT19937 is 32-bit.
    state = [seed]
    for i in range(1, 312):
        last = state[-1]
        state.append((6364136223846793005 * (last ^ (last >> 62)) + i) & _MASK)
    while True:
        for i in range(312):
            z = (state[i] & 0xFFFFFFFF80000000) | (state[(i+1) % 312] & 0x7FFFFFFF)
            x = state[(i+156) % 312] ^ (z >> 1) ^ (0xB5026F5AA96619E9 if z & 1 else 0)
            state[i] = x
            x ^= (x >> 29) & 0x5555555555555555
            x ^= (x << 17) & 0x71D67FFFEDA60000
            x ^= (x << 37) & 0xFFF7EEE000000000
            yield x ^ (x >> 43)


def _split_counts(sizes, seed, class_keys=None):
    # CountsPerClass uses normalized float32 shares and largest remainders.
    rows = int(sizes.sum())
    ratios = np.asarray(CONFIG["ratios"], dtype=np.float32)
    if not np.isfinite(ratios).all() or min(ratios) < 0 or max(ratios) > 1 or ratios[0] <= 0:
        raise ValueError("Invalid Data Split ratios")
    ratios = (ratios / ratios.sum()).astype(np.float64)
    exact = rows * ratios
    need = exact.astype(np.int64)
    for p in np.argsort(need - exact, kind="stable")[:rows - need.sum()]:
        need[p] += 1
    if not need[0]:
        need[1 + np.argmax(need[1:])] -= 1
        need[0] = 1
    exact = sizes[:, None] * ratios
    counts = exact.astype(np.int64)
    need -= counts.sum(axis=0)
    left = sizes - counts.sum(axis=1)
    order = sorted((counts[c, p] - exact[c, p], _mix((seed << 32) + (c if class_keys is None else int(class_keys[c])) + _GOLDEN), c, p)
                   for c in range(len(sizes)) for p in range(3))
    for _, _, c, p in order:
        if left[c] and need[p] > 0:
            counts[c, p] += 1
            left[c] -= 1
            need[p] -= 1
    for c, n in enumerate(left):
        for _ in range(n):
            p = need.argmax()
            counts[c, p] += 1
            need[p] -= 1
    if not counts[:, 0].sum():
        c, p = divmod(int(counts[:, 1:].argmax()), 2)
        counts[c, p+1] -= 1
        counts[c, 0] += 1
    return counts


def partitions(y):
    seed = int(CONFIG["split_seed"])
    groups = {}
    stratified = CONFIG["stratified"] == "true"
    class_keys = None
    if "audio" in CONFIG and stratified:
        # SplitSamples uses the manifest class number for ties, including
        # unsorted or sparse IDs. Compact counts without changing that key.
        class_keys, ids = np.unique(y, return_inverse=True)
    elif REGRESSION and stratified:
        # QuantileBins uses sorted samples, and equal values go in the higher bin.
        sample = np.sort(y[::(len(y) + 999999) // 1000000])
        bins = max(1, min(10, len(y) // 10))
        edges = sample[np.arange(1, bins) * len(sample) // bins]
        ids = np.searchsorted(edges, y, side="right")
    else:
        ids = [groups.setdefault(int(v) if stratified else 0, len(groups)) for v in y]
    counts = _split_counts(np.bincount(ids), seed, class_keys)

    words = _split_words(seed)
    result = np.empty(len(y), dtype=np.int8)
    for i, c in enumerate(ids):
        train, val, test = map(int, counts[c])
        total = train + val + test
        draw = 0
        if CONFIG["split_shuffle"] == "true":
            limit = _MASK - _MASK % total
            word = next(words)
            while word >= limit:
                word = next(words)
            draw = word % total
        p = 0 if draw < train else 1 if draw < train + val else 2
        result[i] = p
        counts[c, p] -= 1
    return result


def train_batches(parts, epoch, config=CONFIG):
    rows = np.flatnonzero(parts == 0)
    size = int(config["batch_size"])
    if size <= 0:
        raise ValueError("Data Loader batch_size must be positive")
    if config["shuffle"] == "true":
        # TrainingEpochSeed and portable::Shuffle for Arrow rows and audio clips.
        seed = _mix(int(config["seed"]) + _GOLDEN * (epoch + 1))
        words = np.random.RandomState(seed & 0xFFFFFFFF)
        for i in range(len(rows), 1, -1):
            product = int(words.randint(1 << 32, dtype=np.uint32)) * i
            while (product & 0xFFFFFFFF) < (1 << 32) % i:
                product = int(words.randint(1 << 32, dtype=np.uint32)) * i
            j = product >> 32
            rows[i-1], rows[j] = rows[j], rows[i-1]
    stop = len(rows)
    if config["drop_last"] == "true":
        stop -= stop % size
    if not stop:
        raise ValueError("Data Loader produces no training batches. Check drop_last and batch_size.")
    for start in range(0, stop, size):
        yield rows[start:start+size]
)PY";

}  // namespace cyxwiz::code_export
