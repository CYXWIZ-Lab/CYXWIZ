#include "studio_canvas_cards.h"

#include "../core/arrow_dataset.h"
#include "../core/data_registry.h"
#include "../core/dense_optimizer_node.h"
#include "../core/studio_canvas_layout.h"
#include "../core/studio_inspector_presentation.h"
#include "ui_tokens.h"

#include <algorithm>
#include <cmath>
#include <optional>
#include <string>
#include <vector>

namespace gui::studio_cards {
namespace ui = cyxwiz::ui;
namespace {
namespace layout = cyxwiz::studio_canvas;

std::string Value(const MLNode& node, const char* key) {
    auto it = node.parameters.find(key);
    return it == node.parameters.end() ? std::string{} : it->second;
}

// Only read the in-memory numeric pixel schema. Never request samples from a
// loader or enumerate files during painting. Unknown formats retain their icon.
template <class Array> bool ReadPixels(const Array& column, int x, int rows, Sample& out) {
    for (int i = 0; i < rows; ++i) {
        if (column.IsNull(i)) return false;
        const float value = static_cast<float>(column.Value(i));
        if (!(value >= 0 && value <= 16)) return false;
        if (i < 3) out.pixels[i * 64 + x] = value / 16;
        ++out.histogram[static_cast<int>(value)];
    }
    return true;
}

std::optional<Sample> ReadSample(const arrow::Table& table) {
    if (table.num_columns() < 64 || table.num_rows() < 3) return {};
    Sample sample;
    for (int x = 0; x < 64; ++x) {
        const auto column = table.GetColumnByName("pixel_" + std::to_string(x));
        if (!column || !column->num_chunks()) return {};
        const auto& a = *column->chunk(0);
        const int rows = static_cast<int>(std::min<int64_t>(a.length(), 128));
        if (rows < 3) return {};
        bool ok = false;
        switch (a.type_id()) {
        case arrow::Type::DOUBLE:
            ok = ReadPixels(static_cast<const arrow::DoubleArray&>(a), x, rows, sample);
            break;
        case arrow::Type::FLOAT:
            ok = ReadPixels(static_cast<const arrow::FloatArray&>(a), x, rows, sample);
            break;
        case arrow::Type::INT64:
            ok = ReadPixels(static_cast<const arrow::Int64Array&>(a), x, rows, sample);
            break;
        case arrow::Type::INT32:
            ok = ReadPixels(static_cast<const arrow::Int32Array&>(a), x, rows, sample);
            break;
        case arrow::Type::UINT8:
            ok = ReadPixels(static_cast<const arrow::UInt8Array&>(a), x, rows, sample);
            break;
        default:
            return {};
        }
        if (!ok) return {};
    }
    return sample;
}

std::pair<std::string, std::string> Setting(const MLNode& n) {
    if (cyxwiz::IsSupportedOptimizerNodeType(n.type)) {
        auto rate = Value(n, "learning_rate");
        return {"Rate", rate.empty() ? Value(n, "lr") : std::move(rate)};
    }
    switch (n.type) {
    case NodeType::Dense:
        return {"Units", Value(n, "units")};
    case NodeType::ReLU:
        return {"f(x)", "max(0,x)"};
    case NodeType::DataInput:
        return {"Rows", Value(n, "loaded_rows")};
    case NodeType::DataLoader:
        return {"Batch", Value(n, "batch_size")};
    case NodeType::DataSplit:
        return {"Train", Value(n, "train_ratio")};
    case NodeType::Normalize: {
        const auto statistics = Value(n, "statistics");
        if (statistics == "training") return {"Stats", "Training rows"};
        if (statistics == "imagenet") return {"Stats", "ImageNet"};
        if (statistics == "per_channel") return {"Stats", "Per channel"};
        if (statistics == "per_bin") return {"Stats", "Per bin"};
        if (statistics == "per_clip") return {"Stats", "Per clip"};
        return {"Std dev", Value(n, "std")};
    }
    case NodeType::CrossEntropyLoss:
        return {"Reduce", Value(n, "reduction")};
    case NodeType::Output:
        return {"Classes", Value(n, "num_classes")};
    case NodeType::Dropout:
        return {"Rate", Value(n, "rate")};
    case NodeType::Conv2D:
        return {"Filters", Value(n, "filters")};
    default:
        return {};
    }
}

void Art(ImDrawList& d, const MLNode& n, ImVec2 lo, ImVec2 hi, ImU32 ink, ImU32 grid, ImFont* icons, const char* glyph,
         const Samples& samples, const std::vector<float>& name_rows) {
    const float w = hi.x - lo.x, h = hi.y - lo.y;
    auto at = [&](float x, float y) { return ImVec2(lo.x + x * w, lo.y + y * h); };
    if (n.type == NodeType::Dense) {
        constexpr int count[] = {5, 8, 4};
        auto point = [&](int j, int k) { return at(.14f + .36f * j, .5f + (k - .5f * (count[j] - 1)) * .108f); };
        for (int j = 0; j < 2; ++j)
            for (int k = 0; k < count[j]; ++k)
                for (int m = 0; m < count[j + 1]; ++m)
                    d.AddLine(point(j, k), point(j + 1, m), (ink & ~IM_COL32_A_MASK) | IM_COL32(0, 0, 0, 42));
        for (int j = 0; j < 3; ++j)
            for (int k = 0; k < count[j]; ++k)
                d.AddCircleFilled(point(j, k), std::max(1.4f, h * .036f),
                                  j == 1 ? ink : ui::ToU32(ui::CurrentTokens().info));
    } else if (n.type == NodeType::ReLU) {
        for (int i = 1; i <= 7; ++i)
            d.AddLine(at(i / 8.f, .1f), at(i / 8.f, .9f), grid);
        for (int i = 1; i <= 4; ++i)
            d.AddLine(at(.07f, i / 5.f), at(.93f, i / 5.f), grid);
        d.AddLine(at(.07f, .8f), at(.5f, .8f), ink, 2);
        d.AddLine(at(.5f, .8f), at(.93f, .14f), ink, 2);
        d.AddCircleFilled(at(.5f, .8f), 2.4f, ink);
    } else if (auto it = samples.find(n.id); it != samples.end() && name_rows.empty()) {
        if (n.type == NodeType::Normalize) {
            const auto& hist = it->second.histogram;
            const float peak = static_cast<float>(*std::max_element(hist.begin(), hist.end()));
            for (int i = 0; i < 17; ++i)
                d.AddRectFilled(at(.05f + i * .053f, .88f - .76f * std::sqrt(hist[i] / peak)),
                                at(.09f + i * .053f, .88f), ink);
        } else {
            const float s = std::min(h / 10, w / 29);
            for (int i = 0; i < 192; ++i) {
                const ImVec2 a(lo.x + w * .5f + (i / 64 * 10 + i % 8 - 14) * s, lo.y + h * .5f + (i % 64 / 8 - 4) * s);
                const int alpha = static_cast<int>(it->second.pixels[i] * 255);
                if (alpha)
                    d.AddRectFilled(a, ImVec2(a.x + s, a.y + s), (ink & ~IM_COL32_A_MASK) | IM_COL32(0, 0, 0, alpha));
            }
        }
    } else {
        // The declared ports describe this instance even before a dataset is loaded.
        // Keep the symbol clear of the pin columns, including for wide glyphs.
        const auto pin = [&](ImVec2 p, float end) {
            d.AddLine(p, at(end, .5f), grid, 1.2f);
            d.AddCircleFilled(p, 1.8f, ink);
        };
        const auto pins = [&](size_t count, float x, float end) {
            const size_t rows = std::min(count, static_cast<size_t>(h / 7.f));
            for (size_t i = 0; i < rows; ++i) pin(at(x, (i + 1.f) / (rows + 1.f)), end);
        };
        pins(n.inputs.size(), .08f, .27f);
        if (name_rows.empty()) pins(n.outputs.size(), .92f, .73f);
        for (const float y : name_rows) pin(ImVec2(at(.92f, 0).x, y), .73f);
        const float sz = std::min(w * .32f, h * .65f);
        const auto size = icons->CalcTextSizeA(sz, FLT_MAX, 0, glyph);
        d.AddText(icons, sz, ImVec2(lo.x + (w - size.x) * .5f, lo.y + (h - size.y) * .5f), ink, glyph);
    }
}
} // namespace

Samples CollectSamples(const std::vector<MLNode>& nodes, const std::vector<NodeLink>& links) {
    Samples samples;
    for (const auto& node : nodes) {
        if (node.type != NodeType::DataInput) continue;
        const auto name = Value(node, "dataset_name");
        if (name.empty()) continue;
        const auto dataset = cyxwiz::DataRegistry::Instance().GetArrowDataset(name);
        if (!dataset) continue;
        const auto table = dataset->GetArrowTable();
        if (!table) continue;
        // Arrow tables are immutable. A replacement even under the same name
        // gets a new preview. Weak keys never keep a user's table resident.
        struct Entry {
            std::weak_ptr<arrow::Table> table;
            std::optional<Sample> sample;
        };
        static thread_local std::vector<Entry> cache;
        std::erase_if(cache, [](const Entry& e) { return e.table.expired(); });
        auto it = std::find_if(cache.begin(), cache.end(), [&](const Entry& e) { return e.table.lock() == table; });
        if (it == cache.end()) {
            cache.push_back({table, ReadSample(*table)});
            it = cache.end() - 1;
        }
        if (it->sample) samples.emplace(node.id, *it->sample);
    }
    if (samples.empty()) return samples;
    // Propagate only through the known unambiguous data path, independent of
    // serialization order. Never use another branch's input as a preview.
    for (auto type : {NodeType::DataSplit, NodeType::DataLoader, NodeType::Normalize}) {
        for (const auto& n : nodes) {
            if (n.type != type) continue;
            const NodeLink* source = nullptr;
            for (const auto& l : links) {
                if (l.to_node != n.id) continue;
                if (source) {
                    source = nullptr;
                    break;
                }
                source = &l;
            }
            if (source && samples.count(source->from_node)) samples.emplace(n.id, samples.at(source->from_node));
        }
    }
    return samples;
}

void Draw(ImDrawList& d, const MLNode& n, const ImVec2& lo, const ImVec2& hi, float z, layout::Detail level,
          ImU32 colour, ImFont* icons, const char* glyph, bool selected, bool show_name, int ordinal, const Samples& samples, float footer,
          const PinNames& names) {
    const auto& t = ui::CurrentTokens();
    const float w = hi.x - lo.x, h = hi.y - lo.y, r = std::min({10 * z, w * .15f, 6.f});
    const ImVec4 tone = ImGui::ColorConvertU32ToFloat4(colour);
    const auto tint = ui::Mix(t.bg_raised, tone, .23f);
    const ImU32 ink = ui::ToU32(ui::Mix(tone, ui::ReadableOn(t, tint), .36f));
    const bool compact = level == layout::Detail::Overview || w < 70 || h < 78;
    const auto bg = compact ? tint : t.bg_raised;
    d.AddRectFilled(lo, hi, ui::ToU32(bg), r, ImDrawFlags_RoundCornersTop);
    if (selected)
        d.AddRect(ImVec2(lo.x - 2, lo.y - 2), ImVec2(hi.x + 2, hi.y + footer + 2), ui::ToU32(t.accent_text), r + 2, 0, 2);
    ImFont* font = ImGui::GetFont();
    const float fs = std::clamp(16 * z, 12.f, 20.f);
    auto width = [](ImFont* f, float s, const std::string& v) { return f->CalcTextSizeA(s, FLT_MAX, 0, v.c_str()).x; };
    auto centered = [&](ImFont* f, float s, float y, ImU32 c, const std::string& v) {
        d.AddText(f, s, ImVec2(lo.x + (w - width(f, s, v)) * .5f, y - s * .5f), c, v.c_str());
    };
    std::string name = show_name ? cyxwiz::studio_inspector::DisplayName(n, ordinal) : "";
    if (name == "CrossEntropy" && width(font, fs, name) > w - 8) name = "Loss";
    const bool fits = !name.empty() && width(font, fs, name) <= w - 8;
    const bool caption = compact && (!fits || h < 42);
    if (caption && selected && !name.empty()) {
        const float tw = width(font, 12, name);
        const float x = lo.x + w * .5f;
        d.AddRectFilled(ImVec2(x - tw * .5f - 5, lo.y - 27), ImVec2(x + tw * .5f + 5, lo.y - 7), ui::ToU32(t.bg_panel),
                        4);
        centered(font, 12, lo.y - 17, ui::ToU32(t.accent_text), name);
    }
    d.PushClipRect(lo, hi, true);
    if (compact) {
        centered(icons, std::min(w * .55f, h * .51f), lo.y + h * (caption ? .5f : .37f), ink, glyph);
        if (!caption) centered(font, fs, lo.y + h * .78f, ui::ToU32(ui::ReadableOn(t, bg)), name);
    } else {
        const float pad = w * .065f, head = h * .24f;
        d.AddRectFilled(lo, ImVec2(hi.x, lo.y + head), ui::ToU32(tint), r, ImDrawFlags_RoundCornersTop);
        const float y = lo.y + (head - fs) * .5f;
        const float icon_width = icons->CalcTextSizeA(fs, FLT_MAX, 0, glyph).x;
        const float x = lo.x + pad + icon_width + 6;
        d.AddText(icons, fs, ImVec2(lo.x + pad, y), ink, glyph);
        const std::string id = "#" + std::to_string(n.id);
        const float available = hi.x - pad - x;
        if (show_name && width(font, fs, name) > available) {
            const char* cut = nullptr;
            font->CalcTextSizeA(fs, std::max(0.f, available - width(font, fs, "...")), 0.f,
                                name.c_str(), nullptr, &cut);
            name = cut && cut > name.c_str() ? name.substr(0, cut - name.c_str()) + "..." : id;
        }
        d.AddText(font, fs, ImVec2(x, y), ui::ToU32(ui::ReadableOn(t, tint)), name.c_str());
        const float ix = hi.x - pad - width(font, 11, id);
        if (level == layout::Detail::Full && ix > x + width(font, fs, name) + 6 && name != id)
            d.AddText(font, 11, ImVec2(ix, lo.y + (head - 11) * .5f), ui::ToU32(t.text_dim), id.c_str());
        const ImVec2 a(lo.x + pad, lo.y + h * layout::kSymbolTop), b(hi.x - pad, lo.y + h * layout::kSymbolBottom);
        d.AddRectFilled(a, b, ui::ToU32(t.bg_window), r * .5f);
        // The names stand against the right edge, each on its pin's row; the symbol has the rest
        float widest = 0;
        const float base = ImGui::GetFontSize(), gap = 4 * z;
        for (const auto& label : names.labels) widest = std::max(widest, width(font, base, label.text));
        const float ns = layout::PinNameSize(names.pitch, names.offset, base, widest, w, h);
        std::vector<float> rows;
        for (size_t i = 0; ns > 0 && i < names.labels.size(); ++i) {
            const auto& label = names.labels[i];
            rows.push_back(lo.y + names.offset + names.pitch * (static_cast<float>(i) + .5f));
            const bool off = label.tone == cyxwiz::audio_input_view::PinLabelTone::Disabled;
            d.AddText(font, ns, ImVec2(b.x - gap - width(font, ns, label.text), rows.back() - ns * .5f),
                      ui::ToU32(off ? t.text_dim : t.text), label.text.c_str());
        }
        const float symbol = rows.empty() ? b.x : b.x - 2 * gap - widest * ns / base;
        Art(d, n, a, ImVec2(symbol, b.y), ink, ui::ToU32(t.border), icons, glyph, samples, rows);
        auto [key, value] = Setting(n);
        const float vs = std::clamp(14 * z, 12.f, 18.f);
        if (value.empty()) {
            key = "Ports";
            value = std::to_string(n.inputs.size()) + " in / " + std::to_string(n.outputs.size()) + " out";
            if (width(font, vs, value) > w - 6)
                value = std::to_string(n.inputs.size()) + " -> " + std::to_string(n.outputs.size());
        }
        const float vw = width(font, vs, value);
        const float baseline = lo.y + h * .89f;
        if (level == layout::Detail::Full && !key.empty() && width(font, vs, key) + vw + 5 <= w - 2 * pad) {
            d.AddText(font, vs, ImVec2(a.x, baseline - vs * .5f), ui::ToU32(t.text), key.c_str());
            d.AddText(font, vs, ImVec2(b.x - vw, baseline - vs * .5f), ui::ToU32(t.text), value.c_str());
        } else if (vw <= w - 6)
            centered(font, vs, baseline, ui::ToU32(t.text), value);
    }
    d.PopClipRect();
}
} // namespace gui::studio_cards
