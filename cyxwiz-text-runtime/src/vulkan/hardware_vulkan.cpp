// Graphics cards: numbers lie in buffers of the library's Vulkan part, and
// whole graphs are given to it.
//
// That part throws its driver's errors. Every call of it stands in a catch
// here (see Ask()), and none of it is used again after one: what it was doing
// is left half done, and it has no way to start anew. Only where a card had no
// memory left, and the library is known to be as good as before, does the call
// fail alone.

#include "hardware.h"

#include "cards.h"
#include "library_rules.h"
#include "log.h"
#include "words.h"

#include "cyxwiz_text_runtime.h"
#include "ggml-backend.h"
#include "ggml-vulkan.h"

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <set>
#include <string_view>
#include <system_error>
#include <utility>

namespace cyxwiz::text_runtime {

const char* const kPartName = "vulkan";
const bool kGraphicsCards = true;

namespace {

constexpr uint64_t kKeyStep = 64;
// Work groups a card surely takes in one direction. Where the library needs more, it ends the program; its other
// operations give a group more than one row then.
constexpr int64_t kMostGroups = 65535;
// Rows or columns one group of the library's product of two tables computes at least.
constexpr int64_t kProductTile = 32;
// Numbers go to a card of its own in pieces of at most this, because the library keeps a buffer of the largest piece.
constexpr size_t kPiece = size_t{16} << 20;
// Tables of up to this many bytes are all made zeros in one job: a card fills that much in less time than one more job takes
// (0.1 ms, and 20 to 40 GB a second, measured on a small one). Larger ones are quicker done row by row, a job for each.
constexpr uint64_t kQuicklyFilled = uint64_t{2} << 20;
// Tokens of a small first part: the library computes this many, and all longer parts, with the same programs of the card's.
constexpr uint64_t kSmallPart = 65;

// ---- The library's part, started once in a program --------------------------------

struct Device {
    ggml_backend_dev_t library = nullptr;
    std::string name;
    DeviceIdentity identity;
    const Card* card = nullptr;  // null: none that is surely this one
    CardLimits limits;
    bool opened = false;
    GraphRules rules;
    ggml_backend_buffer_type_t buffers = nullptr;
    size_t largest_buffer = 0;
    // Held while the library is given a job whose programs it may still have to build. A thread that wants one that another thread
    // is building waits for it, and without end when the driver fails to build it. So no second one may be in there, and the next
    // one must find the part closed: whoever fails closes it before this is given free
    std::unique_ptr<std::mutex> building = std::make_unique<std::mutex>();
};

struct Part {
    // Held while the part starts and while a device is opened: the library guards neither
    std::mutex starting;
    bool started = false;
    std::vector<Card> cards;
    std::vector<Device> devices;
    std::string why_none;  // no device: the reason

    std::mutex closing;
    std::string closed;  // why nothing is asked any more; empty: it is open
};

// Never destroyed: the driver may still be at work when the program ends.
Part& ThePart() {
    static Part* const part = new Part;
    return *part;
}

std::string WhyClosed() {
    Part& part = ThePart();
    const std::lock_guard<std::mutex> lock(part.closing);
    return part.closed;
}

// Gives the words for this error and every later call.
std::string Close(const char* error) {
    Part& part = ThePart();
    std::string words;
    {
        const std::lock_guard<std::mutex> lock(part.closing);
        if (!part.closed.empty()) return part.closed;
        words = std::string("The graphics card part of the text runtime stopped after an error of the card or its driver (") + error +
                "). It is not used again until this program is started again.";
        part.closed = words;
    }
    Log(LogLevel::Error, words.c_str());
    return words;
}

// The card had no memory for something the library takes.
struct NoMemory {};

// Whether an error of the library's says only that, and of a call after which it can be used as before. Of other calls, such as
// a job that is sent or a program that is built, and of other errors of these, something may be left that it stumbles over
// later. Not all of these leave nothing taken: a context whose first fence or pool of commands fails is lost, with the few
// things that were made for it (ggml_backend_vk_init()).
bool OnlyNoMemory(const std::exception& error) {
    constexpr int kNoneOfTheComputers = -1;  // VK_ERROR_OUT_OF_HOST_MEMORY
    constexpr int kNoneOfTheCards = -2;      // VK_ERROR_OUT_OF_DEVICE_MEMORY
    const auto* const coded = dynamic_cast<const std::system_error*>(&error);
    if (coded == nullptr || (coded->code().value() != kNoneOfTheComputers && coded->code().value() != kNoneOfTheCards)) return false;
    const std::string_view words = error.what();
    for (const std::string_view call : {"vk::Device::createBuffer:", "vk::Device::allocateMemory:", "vk::Device::createFence:",
                                        "vk::Device::createCommandPool:", "vk::Device::createSemaphore:",
                                        "Requested buffer size exceeds device buffer size limit:", "No suitable memory type found:"})
        if (words.substr(0, call.size()) == call) return true;
    return false;
}

enum class NoMemoryIs { AnError, Told };

// Every call of the library's Vulkan part. Throws Failed; and NoMemory where `no_memory` says that it is told, which is for
// work that can be left where it stopped.
template <typename Work>
auto Ask(const Work& work, NoMemoryIs no_memory = NoMemoryIs::AnError) -> decltype(work()) {
    const std::string closed = WhyClosed();
    if (!closed.empty()) throw Failed(closed);
    std::string error;
    try {
        return work();
    } catch (const Failed&) {
        throw;
    } catch (const NoMemory&) {  // of an Ask() within this one
        throw;
    } catch (const std::exception& wrong) {
        if (no_memory == NoMemoryIs::Told && OnlyNoMemory(wrong)) throw NoMemory();
        error = Close(wrong.what());
    } catch (...) {
        error = Close("it gave no reason");
    }
    throw Failed(error);
}

// The library looks only at whether they are there, and some of them when Vulkan is started.
void KeepFloats32Bits() {
    for (const char* name : {"GGML_VK_DISABLE_F16", "GGML_VK_DISABLE_COOPMAT", "GGML_VK_DISABLE_COOPMAT2"}) {
        const char* const set = std::getenv(name);
        if (set != nullptr && std::strcmp(set, "1") == 0) continue;
        if (set != nullptr) {
            const std::string note = "text runtime: the environment variable " + std::string(name) + " is '" + set +
                                     "' and is made 1 for this program: the model is computed in 32-bit floats";
            Log(LogLevel::Warning, note.c_str());
        }
#if defined(_WIN32)
        _putenv_s(name, "1");
#else
        setenv(name, "1", 1);
#endif
    }
}

bool SameHardware(const Card& a, const Card& b) {
    return a.identity.vendor_id == b.identity.vendor_id && a.identity.device_id == b.identity.device_id && a.pci == b.pci &&
           std::memcmp(a.identity.uuid, b.identity.uuid, sizeof(a.identity.uuid)) == 0;
}

// The card that is surely the library's device of this name and place, or null.
const Card* CardOf(const std::vector<Card>& cards, const char* name, const char* pci) {
    const Card* found = nullptr;
    for (const Card& card : cards) {
        if (card.name != name || (pci != nullptr && card.pci != pci)) continue;
        // Two that answer to both may be one card with two drivers, or two cards of one kind
        if (found != nullptr && !SameHardware(*found, card)) return nullptr;
        if (found == nullptr) found = &card;
    }
    return found;
}

// What is known of the library's device of this name, whichever of two that are alike it is.
CardLimits LimitsOf(const std::vector<Card>& cards, const char* name) {
    const auto found = std::find_if(cards.begin(), cards.end(), [&](const Card& card) { return card.name == name; });
    return found != cards.end() ? found->limits : CardLimits();
}

// Lists the devices at the first call. Throws Failed.
Part& Start() {
    Part& part = ThePart();
    const std::lock_guard<std::mutex> lock(part.starting);
    if (part.started) {
        const std::string closed = WhyClosed();
        if (!closed.empty()) throw Failed(closed);
        return part;
    }
    TakeLibraryMessages();
    // Drivers have threads of their own, and do not all bear to be unloaded
    StayLoaded();
    Ask([&] {
        part.why_none = FindCards(part.cards);
        if (!part.cards.empty()) {
            KeepFloats32Bits();
            const int count = ggml_backend_vk_get_device_count();
            const ggml_backend_reg_t library = count > 0 ? ggml_backend_vk_reg() : nullptr;
            for (int number = 0; library != nullptr && number < count; ++number) {
                Device device;
                device.library = ggml_backend_reg_dev_get(library, static_cast<size_t>(number));
                ggml_backend_dev_props about = {};
                ggml_backend_dev_get_props(device.library, &about);
                device.name = about.description;
                device.card = CardOf(part.cards, about.description, about.device_id);
                device.limits = LimitsOf(part.cards, about.description);
                if (device.card != nullptr) device.identity = device.card->identity;
                else
                    device.identity.kind =
                        about.type == GGML_BACKEND_DEVICE_TYPE_IGPU ? CYXWIZ_TEXT_RUNTIME_KIND_BUILT_IN : CYXWIZ_TEXT_RUNTIME_KIND_CARD;
                part.devices.push_back(std::move(device));
            }
            if (part.devices.empty()) part.why_none = "its Vulkan driver lists no graphics card the text runtime can use";
        }
        part.started = true;
    });
    return part;
}

Device& DeviceOf(uint32_t number) {
    Part& part = Start();
    if (part.devices.empty()) throw Refused("This computer has no graphics card for the text runtime: " + part.why_none + ".");
    if (number >= part.devices.size())
        throw Refused("There is no graphics card " + std::to_string(number) + ": this computer has " + std::to_string(part.devices.size()) +
                      " that the text runtime can use, counted from 0.");
    return part.devices[number];
}

Memory MemoryNow(const Device& device) {
    if (device.card != nullptr) return MemoryOf(*device.card);
    size_t free_bytes = 0;
    size_t bytes = 0;
    Ask([&] { ggml_backend_dev_memory(device.library, &free_bytes, &bytes); });
    return {bytes, true, (std::min)(free_bytes, bytes)};
}

// Describes a few tables, without memory, to ask the library about them.
class Question {
public:
    Question() {
        MemoryCount count;
        memory_.Take(16 * ggml_tensor_overhead(), "a question to the graphics card", count);
        context_ = DescribeIn(memory_);
    }
    ggml_context* Context() const { return context_.get(); }

private:
    Block memory_;
    text_runtime::Context context_;
};

bool Computes(const Device& device, const ggml_tensor* node) {
    return Ask([&] { return ggml_backend_dev_supports_op(device.library, node); });
}

// Whether the card takes this many bytes as one table.
bool Takes(const Device& device, size_t bytes) {
    const Question question;
    return Computes(device, ggml_new_tensor_1d(question.Context(), GGML_TYPE_I8, static_cast<int64_t>(bytes)));
}

bool HasJoinedAttention(const Device& device) {
    const Question question;
    ggml_context* const context = question.Context();
    ggml_tensor* const q = ggml_new_tensor_3d(context, GGML_TYPE_F32, 8, 1, 1);
    ggml_tensor* const k = ggml_new_tensor_3d(context, GGML_TYPE_F32, 8, static_cast<int64_t>(kKeyStep), 1);
    ggml_tensor* const mask = ggml_new_tensor_2d(context, GGML_TYPE_F16, static_cast<int64_t>(kKeyStep), 1);
    return Computes(device, ggml_flash_attn_ext(context, q, k, k, mask, 1.0f, 0.0f, 0.0f));
}

std::string FreeText(const Memory& memory) {
    return memory.tells_free ? BytesText(memory.free_bytes) + " of it free now" : std::string("it does not tell how much of it is free");
}

Failed NotGiven(const Device& device, const std::string& what) {
    const Memory memory = MemoryNow(device);
    return Failed(device.name + " could not give " + what + "; it has " + BytesText(memory.bytes) + ", " + FreeText(memory) +
                  ". Close other programs that use it, hold fewer positions, or use a smaller model.");
}

}  // namespace

uint32_t CountDevices() { return static_cast<uint32_t>(Start().devices.size()); }

DeviceFacts DescribeDevice(uint32_t number) {
    const Device& device = DeviceOf(number);
    return {device.name, MemoryNow(device), device.identity};
}

GraphRules OpenDevice(uint32_t number) {
    Device& device = DeviceOf(number);
    const std::lock_guard<std::mutex> lock(ThePart().starting);
    if (!device.opened) {
        // Before the library sees it: its error would close the file, for the other cards too
        if (!SharesEnough(device.limits))
            throw Refused(device.name + " shares " + BytesText(device.limits.shared_bytes) +
                          " among the members of one group of its work, and the text runtime needs " + BytesText(kLeastSharedBytes) + ".");
        Ask([&] {
            device.buffers = ggml_backend_vk_buffer_type(number);
            device.largest_buffer = ggml_backend_buft_get_max_size(device.buffers);
            device.rules.alignment = (std::max)(kAlignment, ggml_backend_buft_get_alignment(device.buffers));
        });
        device.rules.key_step = kKeyStep;
        device.rules.whole_key_steps = true;
        device.rules.joined_any_head = false;
        if (HasJoinedAttention(device)) device.rules.joined_heads = JoinedHeads(device.limits);
        device.rules.whole_tables = true;
        device.rules.mean_first = true;
        device.opened = true;
    }
    return device.rules;
}

uint32_t ThreadsFor(uint32_t) { return 0; }

std::string WhyNot(uint32_t number, const ggml_tensor* node) {
    const Device& device = DeviceOf(number);
    size_t largest = ggml_nbytes(node);
    for (const ggml_tensor* source : node->src)
        if (source != nullptr) largest = (std::max)(largest, ggml_nbytes(source));
    const bool too_large = TableTooLarge(device.limits, largest);
    if (too_large || !Computes(device, node))
        return too_large || !Takes(device, largest)
                   ? "needs a table of " + BytesText(largest) + ", more than " + device.name + " takes in one piece"
                   : "is of a kind that " + device.name + " does not compute (" + ggml_op_desc(node) + ")";
    // What the library does not ask itself. A softmax of more rows than one job takes for which it ends the program has more than
    // 16384 columns, and so is too large a table already
    int64_t groups = 0;
    switch (node->op) {
        case GGML_OP_RMS_NORM: groups = (std::max)({node->ne[1], node->ne[2], node->ne[3]}); break;
        case GGML_OP_FLASH_ATTN_EXT: groups = (std::max)(node->src[0]->ne[1], node->src[0]->ne[2]); break;
        case GGML_OP_MUL_MAT:
            // One row at a time has a way of its own, without that limit
            if (ggml_nrows(node) > 1)
                groups = (std::max)((std::max)(node->ne[0], node->ne[1]) / kProductTile + 1, node->ne[2] * node->ne[3]);
            break;
        default: break;
    }
    return groups > kMostGroups ? "has more rows, tokens or heads than " + device.name +
                                      " computes as one job; a smaller longest part may do"
                                : std::string();
}

namespace {

// What the library takes on the side for a node of the largest graph when it is made for `tokens` and `keys` instead.
SideBuffers SideOf(const CardLimits& limits, const ggml_tensor* node, uint64_t tokens, uint64_t keys) {
    const auto size = [&](int source, int dimension) { return static_cast<uint64_t>(node->src[source]->ne[dimension]); };
    switch (node->op) {
        // {head width, queries, heads} and {head width, keys, key heads}
        case GGML_OP_FLASH_ATTN_EXT: return SideOfAttention(limits, size(0, 0), size(0, 2), size(1, 2), size(0, 1) > 1 ? tokens : 1, keys);
        // {keys, queries, heads}
        case GGML_OP_SOFT_MAX: return SideOfSoftMax(keys, (size(0, 1) > 1 ? tokens : 1) * size(0, 2));
        case GGML_OP_MUL_MAT: {
            const uint64_t rows = size(1, 1) > 1 ? tokens : 1;
            // A weight {in, out}; an attention's values {keys, head width, key heads}, for its shares; or its keys {head width, keys, key heads}
            if (node->src[0]->op == GGML_OP_NONE) return SideOfProduct(limits, size(0, 0), size(0, 1), rows, 1);
            if (node->src[1]->op == GGML_OP_SOFT_MAX) return SideOfProduct(limits, keys, size(0, 1), rows, size(1, 2));
            return SideOfProduct(limits, size(0, 0), keys, rows, size(1, 2));
        }
        default: return {};
    }
}

// One of each kind, as far as SideOf() tells them apart.
std::vector<const ggml_tensor*> NodesWithSide(ggml_cgraph* graph) {
    std::vector<const ggml_tensor*> nodes;
    std::set<std::array<int64_t, 9>> seen;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        const ggml_tensor* const node = ggml_graph_node(graph, i);
        if (node->op != GGML_OP_FLASH_ATTN_EXT && node->op != GGML_OP_SOFT_MAX && node->op != GGML_OP_MUL_MAT) continue;
        const int64_t* const a = node->src[0]->ne;
        const int64_t* const b = node->src[1]->ne;  // of a softmax: its mask
        if (seen.insert({node->op, a[0], a[1], a[2], b[0], b[1], b[2], node->src[0]->op, node->src[1]->op}).second) nodes.push_back(node);
    }
    return nodes;
}

}  // namespace

void FinishLayout(const Settings& settings, ggml_cgraph* graph, Layout& layout) {
    const Device& device = DeviceOf(settings.device);
    const uint64_t longest = settings.longest_part;
    const uint64_t rows = settings.CacheRows();

    const std::vector<const ggml_tensor*> nodes = NodesWithSide(graph);
    const auto needed_for = [&](uint64_t tokens, uint64_t keys) {
        SideBuffers needed;
        for (const ggml_tensor* node : nodes) needed = Larger(needed, SideOf(device.limits, node, tokens, keys));
        return needed;
    };

    // The largest job, and the one of each token that is written. Then small ones: the library computes them with other
    // programs of the card's, and a text begins with them. The largest goes only through as much of the model as has something
    // new, because all of it takes a slow card seconds. One token goes through all of it: what is made for the last token only is
    // made for it too. So does the small part, right after one token: the library cuts a job into pieces by the work of the one
    // before, so this one gets the most, and the driver, which takes memory of its own to describe them, has it then
    const uint64_t few = (std::min)(longest, kSmallPart);
    const std::vector<FirstPart> always = {{longest, rows, longest <= kSmallPart}, {1, rows, true}, {few, settings.WholeKeySteps(few), true},
                                           {1, settings.rules.key_step, true}};

    // The library keeps the largest of each buffer, and no part is sure to need the largest of all three. Where others need more
    // than those, they are computed too
    SideBuffers side;
    for (const FirstPart& part : always) side = Larger(side, needed_for(part.tokens, part.keys));
    FirstPart for_x, for_y, for_split;
    const std::vector<uint64_t> keys_to_try = KeysToTry(device.limits, rows, settings.rules.key_step);
    for (const uint64_t tokens : TokensToTry(device.limits, longest))
        for (const uint64_t keys : keys_to_try) {
            if (keys < tokens) continue;
            const SideBuffers needed = needed_for(tokens, keys);
            const FirstPart part = {tokens, keys, tokens == 1};
            if (needed.x > side.x) for_x = part;
            if (needed.y > side.y) for_y = part;
            if (needed.split > side.split) for_split = part;
            side = Larger(side, needed);
        }
    layout.side_bytes = static_cast<size_t>(Aligned(side.x) + Aligned(side.y) + Aligned(side.split) + kSideBytesAlways);

    std::vector<FirstPart>& parts = layout.first_parts;
    for (const FirstPart& part : {for_x, for_y, for_split, always[0], always[1], always[2], always[3]}) {
        const auto same = [&](const FirstPart& other) { return other.tokens == part.tokens && other.keys == part.keys; };
        if (part.tokens != 0 && std::none_of(parts.begin(), parts.end(), same)) parts.push_back(part);
    }

    // The library throws where it asks for a larger buffer than the card gives, and ends the program where it reads one that is
    // larger than a table may be
    const auto check = [&](uint64_t bytes, uint64_t most) {
        if (bytes > most)
            throw Refused("the numbers of its largest part take " + BytesText(bytes) + " in one piece, and " + device.name + " gives at most " +
                          BytesText(most) + " at once; a smaller longest part, or fewer positions, may do");
    };
    check((std::max)(layout.input_bytes, layout.arena_bytes), device.limits.buffer_bytes);
    check((std::max)({side.x, side.y, side.split}), (std::min)(device.limits.table_bytes, device.limits.buffer_bytes));
}

uint64_t TransferBytes(const Settings& settings, const Layout& layout, uint64_t score_width, uint64_t largest_weight) {
    const bool built_in = DeviceOf(settings.device).identity.kind == CYXWIZ_TEXT_RUNTIME_KIND_BUILT_IN;
    // The inputs, the scores here and on their way, and a piece of a weight or of the inputs on its way
    return layout.input_bytes + 2 * Aligned(static_cast<size_t>(score_width) * sizeof(float)) +
           (built_in ? 0 : (std::min)((std::max)(largest_weight, uint64_t{layout.input_bytes}), uint64_t{kPiece}));
}

void CheckMemory(const Settings& settings, uint64_t bytes, const std::string& parts) {
    const Device& device = DeviceOf(settings.device);
    const Memory memory = MemoryNow(device);
    if ((memory.bytes == 0 || bytes <= memory.bytes) && (!memory.tells_free || bytes <= memory.free_bytes)) return;
    throw Failed("The model needs " + BytesText(bytes) + " of memory (" + parts + "), and " + device.name + " has " + BytesText(memory.bytes) + ", " +
                 FreeText(memory) + ". Hold fewer positions, close other programs that use it, or use a smaller model.");
}

// ---- A runtime's share of a card ------------------------------------------------------

struct Hardware::Parts {
    Parts(const Settings& settings, MemoryCount& counted)
        : settings_device(settings.device), device(DeviceOf(settings.device)), alignment(settings.rules.alignment), count(counted) {}

    ~Parts() {
        GiveBack([&] { ggml_backend_free(computing); });
        for (const ggml_backend_buffer_t buffer : buffers) GiveBack([&] { ggml_backend_buffer_free(buffer); });
    }

    // Also after the part was closed. After an error of the driver the library may throw even here; what it then still has goes
    // with the program
    template <typename Work>
    static void GiveBack(const Work& work) {
        try {
            work();
        } catch (...) {
            Close("it did not give back its memory");
        }
    }

    // What the library keeps to compute with: made once, and again after a job that stopped half way for want of memory.
    ggml_backend_t Computing() {
        if (computing != nullptr) return computing;
        try {
            computing = Ask([&] { return ggml_backend_vk_init(settings_device); }, NoMemoryIs::Told);
        } catch (const NoMemory&) {
            throw NotGiven(device, "the memory to begin a job");
        }
        return computing;
    }

    ggml_backend_buffer_t Take(size_t bytes, const char* what) {
        const ggml_backend_buffer_t buffer = Ask([&] { return ggml_backend_buft_alloc_buffer(device.buffers, bytes); });
        if (buffer == nullptr) throw NotGiven(device, BytesText(bytes) + " of memory for " + what);
        buffers.push_back(buffer);
        ++count.taken;
        return buffer;
    }

    // Numbers for a table, in pieces. To memory of the card's that the processor cannot write into, each goes by way of a buffer
    // of the library's; to other memory it is a plain copy.
    static void Send(ggml_tensor* table, const char* numbers, size_t bytes) {
        for (size_t at = 0; at < bytes; at += kPiece) ggml_backend_tensor_set(table, numbers + at, at, (std::min)(kPiece, bytes - at));
    }
    // That buffer is as large as the largest piece so far; what is built in needs none
    void CountPiece(size_t bytes) {
        if (device.identity.kind != CYXWIZ_TEXT_RUNTIME_KIND_BUILT_IN) piece_bytes = (std::max)(piece_bytes, (std::min)(kPiece, bytes));
    }

    ggml_status Give(ggml_cgraph* graph);

    const uint32_t settings_device;
    const Device& device;
    const size_t alignment;
    MemoryCount& count;
    ggml_backend_t computing = nullptr;
    std::vector<ggml_backend_buffer_t> buffers;
    std::vector<ggml_backend_buffer_t> zeros;  // those that were held as zeros
    bool zeros_at_once = false;
    bool programs_built = false;  // all that the graph needs which is bound now
    Ground ground;
    size_t working_bytes = 0;
    size_t side_bytes = 0;

    // In the computer's memory: the inputs as they are sent, and the scores
    Block inputs;
    Block scores;
    size_t piece_bytes = 0;  // the largest piece that is sent, see CountPiece()
    size_t score_bytes = 0;

    // All of the inputs' buffer as one table
    Block sent_description;
    Context sent_context;
    ggml_tensor* sent = nullptr;
};

Hardware::Hardware(const Settings& settings, MemoryCount& count) : parts_(new Parts(settings, count)) {
    parts_->Computing();
}

Hardware::~Hardware() = default;

uint64_t Hardware::Hold(const std::vector<ggml_tensor*>& tables, const char* what, Fresh fresh) {
    const auto bytes_of = [&](size_t table) { return Aligned(ggml_nbytes(tables[table]), parts_->alignment); };
    uint64_t held = 0;
    for (size_t first = 0; first < tables.size();) {
        // As many as one buffer takes; one alone may be larger than the library likes them
        size_t bytes = bytes_of(first);
        size_t end = first + 1;
        while (end < tables.size() && bytes < parts_->device.largest_buffer && bytes_of(end) <= parts_->device.largest_buffer - bytes)
            bytes += bytes_of(end++);
        const ggml_backend_buffer_t buffer = parts_->Take(bytes, what);
        if (fresh == Fresh::Zeros) parts_->zeros.push_back(buffer);
        char* place = Ask([&] {
            if (fresh == Fresh::Zeros) ggml_backend_buffer_clear(buffer, 0);
            return static_cast<char*>(ggml_backend_buffer_get_base(buffer));
        });
        for (; first < end; ++first) {
            tables[first]->data = place;
            tables[first]->buffer = buffer;
            place += bytes_of(first);
        }
        held += bytes;
    }
    // What is built in writes zeros as the processor does
    if (fresh == Fresh::Zeros)
        parts_->zeros_at_once = parts_->device.identity.kind != CYXWIZ_TEXT_RUNTIME_KIND_BUILT_IN && held <= tables.size() * kQuicklyFilled;
    return held;
}

void Hardware::HoldParts(const Layout& layout, uint64_t score_width) {
    Parts& parts = *parts_;
    parts.ground.input_buffer = parts.Take(layout.input_bytes, "the numbers of one part");
    parts.ground.other_buffer = parts.Take(layout.arena_bytes, "the numbers of one part");
    Ask([&] {
        parts.ground.inputs = static_cast<char*>(ggml_backend_buffer_get_base(parts.ground.input_buffer));
        parts.ground.others = static_cast<char*>(ggml_backend_buffer_get_base(parts.ground.other_buffer));
    });
    parts.working_bytes = layout.input_bytes + layout.arena_bytes;
    parts.side_bytes = layout.side_bytes;

    parts.inputs.Take(layout.input_bytes, "the numbers on their way to the graphics card", parts.count);
    parts.CountPiece(layout.input_bytes);
    parts.score_bytes = static_cast<size_t>(score_width) * sizeof(float);
    parts.scores.Take(Aligned(parts.score_bytes), "the scores", parts.count);
    parts.sent_description.Take(2 * ggml_tensor_overhead(), "the description of the inputs", parts.count);
    parts.sent_context = DescribeIn(parts.sent_description);
    parts.sent = ggml_new_tensor_1d(parts.sent_context.get(), GGML_TYPE_I8, static_cast<int64_t>(layout.input_bytes));
    parts.sent->data = parts.ground.inputs;
    parts.sent->buffer = parts.ground.input_buffer;
}

const Ground& Hardware::PartsGround() const { return parts_->ground; }

InputWindow Hardware::Inputs() const { return {parts_->inputs.Data(), parts_->ground.inputs}; }

void Hardware::Write(ggml_tensor* table, const void* numbers) {
    const size_t bytes = ggml_nbytes(table);
    try {
        Ask([&] { Parts::Send(table, static_cast<const char*>(numbers), bytes); }, NoMemoryIs::Told);
    } catch (const NoMemory&) {
        // Nothing of the piece was sent, and the library asks for its buffer again with the next one
        throw NotGiven(parts_->device, BytesText((std::min)(kPiece, bytes)) + " of memory for a weight on its way to it");
    }
    parts_->CountPiece(bytes);
}

void Hardware::Zero(ggml_tensor* table, size_t offset, size_t bytes) {
    Ask([&] { ggml_backend_tensor_memset(table, 0, offset, bytes); });
}

bool Hardware::ZeroAll() {
    if (!parts_->zeros_at_once) return false;
    Ask([&] {
        for (const ggml_backend_buffer_t buffer : parts_->zeros) ggml_backend_buffer_clear(buffer, 0);
    });
    return true;
}

void Hardware::Prepare(ggml_cgraph*) { parts_->programs_built = false; }

// Returns while the card computes. The library chooses its programs by the kinds, types and shapes of a graph's tables, never by
// where a table begins, which is all that changes between two jobs of one graph. So once it was given, all it needs is built, and
// it need not wait while another runtime's programs are. Most of the tokens that are written are such jobs
ggml_status Hardware::Parts::Give(ggml_cgraph* graph) {
    std::unique_lock<std::mutex> lock(*device.building, std::defer_lock);
    if (!programs_built) lock.lock();
    const ggml_status status = Ask([&] { return ggml_backend_graph_compute_async(computing, graph); }, NoMemoryIs::Told);
    programs_built = status == GGML_STATUS_SUCCESS;
    return status;
}

ggml_status Hardware::Compute(ggml_cgraph* graph, size_t input_bytes, const ggml_tensor* scores) {
    const ggml_backend_t computing = parts_->Computing();
    try {
        return Ask(
            [&] {
                Parts::Send(parts_->sent, parts_->inputs.Data(), input_bytes);
                const ggml_status status = parts_->Give(graph);
                if (status == GGML_STATUS_SUCCESS && scores != nullptr)
                    ggml_backend_tensor_get_async(computing, scores, parts_->scores.Data(), 0, parts_->score_bytes);
                // Waited for at every part: the inputs of the next one take the place of these, and a caller that stops
                // the work wants the card free
                ggml_backend_synchronize(computing);
                return status;
            },
            NoMemoryIs::Told);
    } catch (const NoMemory&) {
        // The job is left half described in what it is computed with. That goes; the buffers and the card are as they were
        parts_->computing = nullptr;
        Ask([&] { ggml_backend_free(computing); });
        throw NotGiven(parts_->device, "the memory the library takes beside the model to compute it, " + BytesText(parts_->side_bytes) +
                                           " on the card and a little of the computer's beside it");
    }
}

const float* Hardware::Scores() const { return reinterpret_cast<const float*>(parts_->scores.Data()); }

uint64_t Hardware::WorkingBytes() const { return parts_->working_bytes + parts_->side_bytes; }

uint64_t Hardware::ComputerBytes() const { return parts_->inputs.Bytes() + 2 * parts_->scores.Bytes() + parts_->piece_bytes; }

std::string Hardware::Words() const { return parts_->device.name; }

}  // namespace cyxwiz::text_runtime
