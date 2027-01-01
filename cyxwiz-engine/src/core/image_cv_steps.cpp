#include "image_cv_steps.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <sstream>

namespace cyxwiz {

namespace {

const char* kTimes = " \xC3\x97 ";

std::string Number(float v) {
    char out[32];
    std::snprintf(out, sizeof(out), "%g", v);
    return out;
}

// "2.0" for whole numbers, so a setting reads as a setting ("CLAHE 2.0 / 8").
std::string Setting(float v) {
    char out[32];
    std::snprintf(out, sizeof(out), v == std::floor(v) ? "%.1f" : "%g", v);
    return out;
}

std::string Size(size_t width, size_t height) {
    return std::to_string(width) + kTimes + std::to_string(height);
}

bool Odd(int v) { return v > 0 && v % 2 == 1; }

// Twice the signed area of the triangle a, b, c (points as fractions).
float Area2(const std::array<float, 8>& p, int a, int b, int c) {
    return (p[2 * b] - p[2 * a]) * (p[2 * c + 1] - p[2 * a + 1]) -
           (p[2 * c] - p[2 * a]) * (p[2 * b + 1] - p[2 * a + 1]);
}

std::string CheckPoints(const std::array<float, 8>& p, int count, const char* what, const char* noun) {
    for (int i = 0; i < count; ++i) {
        if (!(p[2 * i] >= 0.0f && p[2 * i] <= 1.0f && p[2 * i + 1] >= 0.0f && p[2 * i + 1] <= 1.0f))
            return std::string(noun) + " " + std::to_string(i + 1) + " of the " + what +
                   " is outside the image: points are fractions from 0 to 1";
    }
    for (int a = 0; a < count; ++a)
        for (int b = a + 1; b < count; ++b)
            for (int c = b + 1; c < count; ++c)
                if (std::fabs(Area2(p, a, b, c)) < 1e-4f)
                    return std::string("three of the ") + what + " points lie on one line: the warp is undefined";
    return "";
}

size_t Half(size_t side) { return (side + 1) / 2; }  // cv::pyrDown

const char* EdgeName(CvEdgeMethod m) {
    switch (m) {
        case CvEdgeMethod::Canny: return "Canny";
        case CvEdgeMethod::Sobel: return "Sobel";
        case CvEdgeMethod::Laplacian: return "Laplacian";
        case CvEdgeMethod::Scharr: return "Scharr";
        case CvEdgeMethod::LoG: return "LoG";
        case CvEdgeMethod::DoG: return "DoG";
        case CvEdgeMethod::Custom: return "custom";
    }
    return "edges";
}

const char* WarpName(CvWarpMethod m) {
    switch (m) {
        case CvWarpMethod::FourCorners: return "four corners";
        case CvWarpMethod::ThreePoints: return "three points";
        case CvWarpMethod::LogPolar: return "log-polar";
        case CvWarpMethod::LinearPolar: return "linear-polar";
    }
    return "warp";
}

// A gradient pair, whose Direction is read: Sobel, Scharr, a custom kernel used as x and y.
bool Gradient(const CvImageStep& s) {
    return s.edge_method == CvEdgeMethod::Sobel || s.edge_method == CvEdgeMethod::Scharr ||
           (s.edge_method == CvEdgeMethod::Custom && s.edge_custom_pair);
}

// ", x" for a Sobel or Scharr direction other than the magnitude.
const char* EdgeDirectionSuffix(const CvImageStep& s) {
    if (!Gradient(s)) return "";
    switch (s.edge_direction) {
        case CvEdgeDirection::Magnitude: return "";
        case CvEdgeDirection::X: return ", x";
        case CvEdgeDirection::Y: return ", y";
        case CvEdgeDirection::Angle: return ", angle";
    }
    return "";
}

bool Polar(CvWarpMethod m) { return m == CvWarpMethod::LogPolar || m == CvWarpMethod::LinearPolar; }

const char* FilterPresetName(CvFilterPreset p) {
    switch (p) {
        case CvFilterPreset::Custom: return "custom";
        case CvFilterPreset::Identity: return "Identity";
        case CvFilterPreset::Box: return "Box";
        case CvFilterPreset::Sharpen: return "Sharpen";
        case CvFilterPreset::Emboss: return "Emboss";
        case CvFilterPreset::Outline: return "Outline";
        case CvFilterPreset::PrewittX: return "Prewitt x";
        case CvFilterPreset::PrewittY: return "Prewitt y";
        case CvFilterPreset::RobertsX: return "Roberts x";
        case CvFilterPreset::RobertsY: return "Roberts y";
        case CvFilterPreset::Kirsch: return "Kirsch";
        case CvFilterPreset::Robinson: return "Robinson";
    }
    return "custom";
}

bool Compass(CvFilterPreset p) { return p == CvFilterPreset::Kirsch || p == CvFilterPreset::Robinson; }

// "4, 8": pixels per cycle, split by spaces or commas.
bool ReadWavelengths(const std::string& text, std::vector<float>& out, std::string& why) {
    std::string spaced = text;
    std::replace(spaced.begin(), spaced.end(), ',', ' ');
    std::istringstream in(spaced);
    for (std::string token; in >> token;) {
        char* end = nullptr;
        const float v = std::strtof(token.c_str(), &end);
        if (end != token.c_str() + token.size() || !std::isfinite(v)) {
            why = "the wavelengths have something that is not a number: " + token;
            return false;
        }
        if (!(v >= 2.0f)) {
            why = "a wavelength must be 2 pixels or more (a stripe and its gap)";
            return false;
        }
        if (std::find(out.begin(), out.end(), v) != out.end()) {
            why = "wavelength " + Number(v) + " is given twice";
            return false;
        }
        out.push_back(v);
    }
    if (out.empty()) why = "give at least one wavelength, in pixels";
    return !out.empty();
}

// The envelope's sigma for a half-response bandwidth in octaves.
float GaborSigma(float wavelength, float bandwidth) {
    const float p = std::pow(2.0f, bandwidth);
    return wavelength / 3.14159265358979f * std::sqrt(std::log(2.0f) / 2.0f) * (p + 1.0f) / (p - 1.0f);
}

// cv::getGaborKernel's values (the same axes and storage order), then zero
// mean and absolute values that sum to 1.
FilterKernel GaborKernel(int side, float sigma, float theta, float wavelength, float aspect, float phase) {
    FilterKernel k{side, side, std::vector<float>(static_cast<size_t>(side) * side)};
    const int r = side / 2;
    const double sx = sigma, sy = sigma / aspect, c = std::cos(theta), s = std::sin(theta);
    for (int y = -r; y <= r; ++y)
        for (int x = -r; x <= r; ++x) {
            const double along = x * c + y * s, across = -x * s + y * c;
            const double v = std::exp(-0.5 * (along * along / (sx * sx) + across * across / (sy * sy))) *
                             std::cos(2.0 * 3.14159265358979323846 * along / wavelength + phase);
            k.values[static_cast<size_t>(r - y) * side + static_cast<size_t>(r - x)] = static_cast<float>(v);
        }
    const float mean = k.Sum() / static_cast<float>(k.values.size());
    float size = 0.0f;
    for (float& v : k.values) {
        v -= mean;
        size += std::fabs(v);
    }
    if (size > 0.0f)
        for (float& v : k.values) v /= size;
    return k;
}

// A 3 x 3 compass kernel facing north, turned clockwise in steps of 45
// degrees: its eight outer values move round the ring.
FilterKernel Turned(const std::array<float, 9>& north, int steps) {
    static const int kRing[8] = {0, 1, 2, 5, 8, 7, 6, 3};
    FilterKernel k{3, 3, std::vector<float>(north.begin(), north.end())};
    for (int i = 0; i < 8; ++i) k.values[static_cast<size_t>(kRing[(i + steps) % 8])] = north[static_cast<size_t>(kRing[i])];
    return k;
}

}  // namespace

bool ReadKernel(const std::string& text, FilterKernel& kernel, std::string& why) {
    kernel = {};
    std::string rows_text = text;
    std::replace(rows_text.begin(), rows_text.end(), '\n', ';');
    std::istringstream rows(rows_text);
    for (std::string row; std::getline(rows, row, ';');) {
        std::replace(row.begin(), row.end(), ',', ' ');
        std::istringstream in(row);
        std::vector<float> values;
        bool numbers = true;
        for (std::string token; numbers && in >> token;) {
            char* end = nullptr;
            const float v = std::strtof(token.c_str(), &end);
            numbers = end == token.c_str() + token.size() && std::isfinite(v);
            if (numbers) values.push_back(v);
        }
        if (!numbers) {
            why = "the kernel has something that is not a number in row " + std::to_string(kernel.rows + 1);
            return false;
        }
        if (values.empty()) continue;  // a trailing ';' or an empty line
        if (kernel.rows > 0 && static_cast<int>(values.size()) != kernel.cols) {
            why = "the kernel's rows differ in length: row " + std::to_string(kernel.rows + 1) + " has " +
                  std::to_string(values.size()) + ", the rows before it " + std::to_string(kernel.cols);
            return false;
        }
        kernel.cols = static_cast<int>(values.size());
        ++kernel.rows;
        kernel.values.insert(kernel.values.end(), values.begin(), values.end());
    }
    if (kernel.rows == 0) {
        why = "the kernel is empty: type its rows, split by ';' (0 -1 0; -1 5 -1; 0 -1 0)";
        return false;
    }
    if (kernel.rows > kFilterKernelMaxSide || kernel.cols > kFilterKernelMaxSide) {
        why = "the kernel is " + std::to_string(kernel.rows) + " rows by " + std::to_string(kernel.cols) +
              " numbers: at most " + std::to_string(kFilterKernelMaxSide) + " each way";
        return false;
    }
    return true;
}

float FilterKernel::Sum() const { return std::accumulate(values.begin(), values.end(), 0.0f); }

bool DescribeGaborBank(const CvImageStep& s, std::vector<GaborFilter>& bank, std::string* why) {
    bank.clear();
    const auto fail = [&](const std::string& reason) {
        if (why) *why = reason;
        return false;
    };
    if (s.gabor_orientations < 1 || s.gabor_orientations > 16) return fail("orientations must be from 1 to 16");
    if (!(s.gabor_bandwidth >= 0.25f && s.gabor_bandwidth <= 4.0f)) return fail("bandwidth must be from 0.25 to 4 octaves");
    if (!(s.gabor_aspect >= 0.1f && s.gabor_aspect <= 1.0f)) return fail("aspect must be from 0.1 to 1");
    std::vector<float> wavelengths;
    std::string reason;
    if (!ReadWavelengths(s.gabor_wavelengths, wavelengths, reason)) return fail(reason);
    const size_t count = wavelengths.size() * static_cast<size_t>(s.gabor_orientations);
    if (count > kGaborMaxChannels)
        return fail(std::to_string(s.gabor_orientations) + " orientations" + kTimes + std::to_string(wavelengths.size()) +
                    " wavelengths is " + std::to_string(count) + " channels: at most " +
                    std::to_string(kGaborMaxChannels));
    for (const float wavelength : wavelengths) {
        const float sigma = GaborSigma(wavelength, s.gabor_bandwidth);
        // Two sigmas of the window's longer side (along the stripes) each way.
        const double reach = std::ceil(2.0 * static_cast<double>(sigma) / s.gabor_aspect);
        if (!(2.0 * reach + 1.0 <= kGaborKernelMaxSide)) {
            bank.clear();
            return fail("wavelength " + Number(wavelength) + " needs a kernel wider than " +
                        std::to_string(kGaborKernelMaxSide) + " pixels: use a shorter wavelength, a wider "
                        "bandwidth or a rounder aspect");
        }
        const int side = 2 * static_cast<int>(reach) + 1;
        for (int k = 0; k < s.gabor_orientations; ++k)
            bank.push_back({180.0f * static_cast<float>(k) / static_cast<float>(s.gabor_orientations), wavelength,
                            sigma, side, {}, {}});
    }
    return true;
}

bool ResolveGaborBank(const CvImageStep& s, std::vector<GaborFilter>& bank, std::string* why) {
    if (!DescribeGaborBank(s, bank, why)) return false;
    for (auto& g : bank) {
        const float theta = g.degrees * 3.14159265358979f / 180.0f;
        g.even = GaborKernel(g.side, g.sigma, theta, g.wavelength, s.gabor_aspect, 0.0f);
        g.odd = GaborKernel(g.side, g.sigma, theta, g.wavelength, s.gabor_aspect, -1.5707963267949f);
    }
    return true;
}

std::vector<std::string> GaborChannelNames(const CvImageStep& s) {
    std::vector<GaborFilter> bank;
    std::vector<std::string> names;
    if (DescribeGaborBank(s, bank))
        for (const auto& f : bank) names.push_back("gabor " + Number(f.degrees) + " deg " + Number(f.wavelength) + " px");
    return names;
}

bool ResolveFilterKernel(const CvImageStep& s, FilterKernel& k, std::string* why) {
    const int turn = static_cast<int>(s.filter_direction);
    switch (s.filter_preset) {
        case CvFilterPreset::Custom: {
            std::string reason;
            if (!ReadKernel(s.filter_kernel, k, reason)) {
                if (why) *why = reason;
                return false;
            }
            break;
        }
        case CvFilterPreset::Identity: k = {3, 3, {0, 0, 0, 0, 1, 0, 0, 0, 0}}; break;
        case CvFilterPreset::Box: k = {3, 3, std::vector<float>(9, 1.0f / 9.0f)}; break;
        case CvFilterPreset::Sharpen: k = {3, 3, {0, -1, 0, -1, 5, -1, 0, -1, 0}}; break;
        case CvFilterPreset::Emboss: k = {3, 3, {-2, -1, 0, -1, 1, 1, 0, 1, 2}}; break;
        case CvFilterPreset::Outline: k = {3, 3, {-1, -1, -1, -1, 8, -1, -1, -1, -1}}; break;
        case CvFilterPreset::PrewittX: k = {3, 3, {-1, 0, 1, -1, 0, 1, -1, 0, 1}}; break;
        case CvFilterPreset::PrewittY: k = {3, 3, {-1, -1, -1, 0, 0, 0, 1, 1, 1}}; break;
        case CvFilterPreset::RobertsX: k = {2, 2, {1, 0, 0, -1}}; break;
        case CvFilterPreset::RobertsY: k = {2, 2, {0, 1, -1, 0}}; break;
        case CvFilterPreset::Kirsch: k = Turned({5, 5, 5, -3, 0, -3, -3, -3, -3}, turn); break;
        case CvFilterPreset::Robinson: k = Turned({1, 2, 1, 0, 0, 0, -1, -2, -1}, turn); break;
    }
    if (s.filter_normalize) {
        const float sum = k.Sum();
        if (std::fabs(sum) > 1e-6f)
            for (float& v : k.values) v /= sum;
    }
    return true;
}

bool ResolveEdgeKernel(const CvImageStep& s, FilterKernel& k, std::string* why) {
    std::string reason;
    if (ReadKernel(s.edge_custom_kernel, k, reason)) return true;
    if (why) *why = reason;
    return false;
}

KernelGrid SplitKernelGrid(const std::string& text) {
    KernelGrid grid;
    std::string rows_text = text;
    std::replace(rows_text.begin(), rows_text.end(), '\n', ';');
    std::istringstream rows(rows_text);
    std::vector<std::vector<std::string>> cells;
    for (std::string row; std::getline(rows, row, ';');) {
        std::replace(row.begin(), row.end(), ',', ' ');
        std::istringstream in(row);
        std::vector<std::string> tokens;
        for (std::string token; in >> token;) tokens.push_back(token);
        if (tokens.empty()) continue;  // a trailing ';' or an empty line
        grid.cols = std::max(grid.cols, static_cast<int>(tokens.size()));
        cells.push_back(std::move(tokens));
    }
    grid.rows = static_cast<int>(cells.size());
    for (auto& row : cells) {
        row.resize(static_cast<size_t>(grid.cols), "0");
        grid.cells.insert(grid.cells.end(), row.begin(), row.end());
    }
    return grid;
}

std::string JoinKernelGrid(const KernelGrid& grid) {
    std::string text;
    for (int r = 0; r < grid.rows; ++r) {
        if (r > 0) text += "; ";
        for (int c = 0; c < grid.cols; ++c) {
            if (c > 0) text += ' ';
            const std::string& cell = grid.cells[static_cast<size_t>(r * grid.cols + c)];
            text += cell.empty() ? std::string("0") : cell;
        }
    }
    return text;
}

std::string KernelTextAsLines(const std::string& text) {
    std::string lines;
    bool line_start = true;
    for (const char ch : text) {
        if (ch == ';' || ch == '\n') {
            lines += '\n';
            line_start = true;
        } else if (!(line_start && (ch == ' ' || ch == '\t' || ch == '\r'))) {
            lines += ch;
            line_start = false;
        }
    }
    return lines;
}

std::string KernelLinesAsText(const std::string& lines) {
    std::string text;
    for (const char ch : lines) {
        if (ch == '\r') continue;
        if (ch == '\n') text += "; ";
        else text += ch;
    }
    return text;
}

void ResizeKernelGrid(KernelGrid& grid, int rows, int cols) {
    rows = std::clamp(rows, 1, kFilterKernelMaxSide);
    cols = std::clamp(cols, 1, kFilterKernelMaxSide);
    std::vector<std::string> cells(static_cast<size_t>(rows * cols), "0");
    for (int r = 0; r < std::min(rows, grid.rows); ++r)
        for (int c = 0; c < std::min(cols, grid.cols); ++c)
            cells[static_cast<size_t>(r * cols + c)] = grid.cells[static_cast<size_t>(r * grid.cols + c)];
    grid.rows = rows;
    grid.cols = cols;
    grid.cells = std::move(cells);
}

bool KernelCellNumber(const std::string& cell, float& value) {
    if (cell.empty()) {
        value = 0.0f;
        return true;
    }
    char* end = nullptr;
    value = std::strtof(cell.c_str(), &end);
    return end == cell.c_str() + cell.size() && std::isfinite(value);
}

std::string KernelSumText(const KernelGrid& grid) {
    float sum = 0.0f;
    for (const auto& cell : grid.cells) {
        float v = 0.0f;
        if (!KernelCellNumber(cell, v)) return "A cell is not a number: fix the marked cell.";
        sum += v;
    }
    if (std::fabs(sum) < 1e-6f) return "Sum 0: flat areas give 0, only changes in brightness answer.";
    return "Sum " + Number(sum) + ": flat areas answer too, at " + Number(sum) +
           " times their brightness. Edge kernels usually sum to 0.";
}

const std::vector<KernelPreset>& EdgeKernelPresets() {
    static const std::vector<KernelPreset> presets = {
        {"Sobel x (3 \xC3\x97 3)", "-1 0 1; -2 0 2; -1 0 1", true},
        {"Prewitt x (3 \xC3\x97 3)", "-1 0 1; -1 0 1; -1 0 1", true},
        {"Scharr x (3 \xC3\x97 3)", "-3 0 3; -10 0 10; -3 0 3", true},
        {"Sobel x (5 \xC3\x97 5)",
         "-1 -2 0 2 1; -4 -8 0 8 4; -6 -12 0 12 6; -4 -8 0 8 4; -1 -2 0 2 1", true},
        {"Laplacian (3 \xC3\x97 3)", "0 1 0; 1 -4 1; 0 1 0", false},
        {"Roberts (2 \xC3\x97 2)", "1 0; 0 -1", false},
        {"All zeros (3 \xC3\x97 3)", "0 0 0; 0 0 0; 0 0 0", true},
    };
    return presets;
}

std::string ValidateCvImageStep(const CvImageStep& s, const image::ImageShape& in) {
    if (in.height == 0 || in.width == 0) return "the image has no pixels";
    if (in.channels == 0) return "the image has no channels";
    // Every other step runs on each channel alone when the image is neither grey nor RGB.
    if ((s.kind == CvImageStepKind::Edges || s.kind == CvImageStepKind::Gabor) && in.channels != 1 && in.channels != 3)
        return "needs grey or RGB images: these have " + std::to_string(in.channels) +
               " channels. Put it before the step that adds channels";
    const size_t side = std::min(in.height, in.width);
    switch (s.kind) {
        case CvImageStepKind::Contrast:
            if (!(s.clip_limit > 0.0f)) return "clip limit must be greater than 0";
            if (s.tile_grid < 1 || static_cast<size_t>(s.tile_grid) > side)
                return "tile grid must be from 1 to " + std::to_string(side) + " (the image's shorter side)";
            return "";
        case CvImageStepKind::Denoise:
            if (!(s.strength > 0.0f)) return "strength must be greater than 0";
            if (!(s.colour_strength >= 0.0f)) return "colour strength must be 0 or more";
            if (!Odd(s.patch_size)) return "patch size must be an odd number of pixels";
            if (!Odd(s.search_size) || s.search_size < s.patch_size)
                return "search size must be odd and at least the patch size";
            return "";
        case CvImageStepKind::Sharpen:
            if (!(s.amount >= 0.0f)) return "amount must be 0 or more";
            if (!(s.radius > 0.0f)) return "radius must be greater than 0";
            if (!(s.threshold >= 0.0f && s.threshold <= 1.0f)) return "threshold must be from 0 to 1";
            return "";
        case CvImageStepKind::Edges:
            if (s.edge_method == CvEdgeMethod::Canny) {
                if (!(s.threshold1 >= 0.0f) || !(s.threshold2 >= s.threshold1))
                    return "thresholds must be 0 or more, the second at least the first";
            } else if (s.edge_method == CvEdgeMethod::Sobel) {
                if (s.edge_kernel != 1 && s.edge_kernel != 3 && s.edge_kernel != 5 && s.edge_kernel != 7)
                    return "kernel size must be 1, 3, 5 or 7 for Sobel";
            } else if (s.edge_method == CvEdgeMethod::Laplacian) {
                if (!Odd(s.edge_kernel) || s.edge_kernel > 31) return "kernel size must be odd, at most 31, for Laplacian";
            } else if (s.edge_method == CvEdgeMethod::LoG) {
                if (!Odd(s.edge_kernel) || s.edge_kernel > 31) return "kernel size must be odd, at most 31, for LoG";
                if (!(s.edge_sigma > 0.0f)) return "sigma must be greater than 0";
            } else if (s.edge_method == CvEdgeMethod::DoG) {
                if (!(s.edge_sigma > 0.0f)) return "sigma must be greater than 0";
                if (!(s.edge_sigma2 > s.edge_sigma))
                    return "the second sigma must be greater than the first (" + Number(s.edge_sigma) + ")";
            } else if (s.edge_method == CvEdgeMethod::Custom) {
                FilterKernel k;
                std::string why;
                if (!ResolveEdgeKernel(s, k, &why)) return why;
                if (static_cast<size_t>(std::max(k.rows, k.cols)) > side)
                    return "the kernel is " + std::to_string(k.cols) + kTimes + std::to_string(k.rows) +
                           ": at most " + std::to_string(side) + " each way here (the image's shorter side)";
            }
            return "";
        case CvImageStepKind::Filter: {
            FilterKernel k;
            std::string why;
            if (!ResolveFilterKernel(s, k, &why)) return why;
            if (static_cast<size_t>(std::max(k.rows, k.cols)) > side)
                return "the kernel is " + std::to_string(k.cols) + kTimes + std::to_string(k.rows) +
                       ": at most " + std::to_string(side) + " each way here (the image's shorter side)";
            return "";
        }
        case CvImageStepKind::Gabor: {
            std::vector<GaborFilter> bank;
            std::string why;
            if (!DescribeGaborBank(s, bank, &why)) return why;
            for (const auto& f : bank)
                if (static_cast<size_t>(f.side) > side)
                    return "wavelength " + Number(f.wavelength) + " needs a " + std::to_string(f.side) + kTimes +
                           std::to_string(f.side) + " kernel: at most " + std::to_string(side) +
                           " each way here (the image's shorter side). Use a shorter wavelength, a wider "
                           "bandwidth or a rounder aspect";
            return "";
        }
        case CvImageStepKind::Smooth:
            if (!Odd(s.kernel_size)) return "kernel size must be an odd number of pixels";
            if (s.smooth_method == CvSmoothMethod::Median && s.kernel_size > 255)
                return "median kernel size must be at most 255 pixels";
            if (static_cast<size_t>(s.kernel_size) > side)
                return "kernel size must be at most " + std::to_string(side) + " (the image's shorter side)";
            if (s.smooth_method == CvSmoothMethod::Bilateral && !(s.sigma_color > 0.0f && s.sigma_space > 0.0f))
                return "colour and space sigmas must be greater than 0";
            return "";
        case CvImageStepKind::Warp:
            if (s.out_width < 0 || s.out_height < 0) return "output size must be 0 (the input's) or more";
            if (Polar(s.warp_method)) {
                if (s.out_width > 0 || s.out_height > 0)
                    return "a polar warp keeps the input's size: leave the output size at 0";
                if (!(s.center_x >= 0.0f && s.center_x <= 1.0f && s.center_y >= 0.0f && s.center_y <= 1.0f))
                    return "the centre is outside the image: it is a fraction from 0 to 1";
                if (!(s.max_radius > 0.0f)) return "radius must be greater than 0";
                return "";
            } else {
                const int count = s.warp_method == CvWarpMethod::FourCorners ? 4 : 3;
                const char* noun = count == 4 ? "Corner" : "Point";
                if (auto why = CheckPoints(s.source_points, count, "source", noun); !why.empty()) return why;
                return CheckPoints(s.target_points, count, "target", noun);
            }
        case CvImageStepKind::Pyramid: {
            if (s.levels < 1) return "levels must be 1 or more";
            if (s.pyramid == CvPyramidOperation::Up) {
                const size_t longest = std::max(in.height, in.width) << std::min(s.levels, 16);
                if (s.levels > 16 || longest > 4096)
                    return std::to_string(s.levels) + " levels up from " + Size(in.width, in.height) +
                           " is over 4096 pixels a side";
                return "";
            }
            // Down keeps sides of at least 5; Detail at level n subtracts level
            // n + 1, which needs sides of at least 2.
            const size_t smallest = s.pyramid == CvPyramidOperation::Down ? 5 : 2;
            size_t h = in.height, w = in.width;
            int ok = 0;
            for (int i = 0; i < s.levels; ++i) {
                h = Half(h);
                w = Half(w);
                if (std::min(h, w) >= smallest) ok = i + 1;
            }
            if (ok == 0) {
                const size_t h1 = Half(in.height), w1 = Half(in.width);
                return std::string(s.pyramid == CvPyramidOperation::Down ? "1 level down" : "1 level of detail") +
                       " from " + Size(in.width, in.height) + " gives " + Size(w1, h1) + ", under " +
                       std::to_string(smallest) + " pixels a side: use a larger Resize";
            }
            if (ok < s.levels)
                return std::to_string(s.levels) + " levels " +
                       (s.pyramid == CvPyramidOperation::Down ? "down" : "of detail") + " from " +
                       Size(in.width, in.height) + " gives " + Size(w, h) + ": at most " + std::to_string(ok) +
                       " level" + (ok == 1 ? "" : "s") + " here";
            return "";
        }
    }
    return "unknown OpenCV step";
}

image::ImageShape CvImageShapeAfter(const CvImageStep& s, const image::ImageShape& in) {
    image::ImageShape out = in;
    switch (s.kind) {
        case CvImageStepKind::Edges:
            out.channels = s.edge_keep_image ? in.channels + 1 : 1;
            break;
        case CvImageStepKind::Gabor: {
            // One channel per filter; a bank that cannot be read is refused before it runs.
            std::vector<GaborFilter> bank;
            DescribeGaborBank(s, bank);
            const size_t filters = std::max<size_t>(1, bank.size());
            out.channels = (s.gabor_keep_image ? in.channels : 0) + filters;
            break;
        }
        case CvImageStepKind::Warp:
            if (s.out_width > 0) out.width = static_cast<size_t>(s.out_width);
            if (s.out_height > 0) out.height = static_cast<size_t>(s.out_height);
            break;
        case CvImageStepKind::Pyramid: {
            const int halvings = s.pyramid == CvPyramidOperation::Down ? s.levels
                                 : s.pyramid == CvPyramidOperation::Detail ? s.levels - 1 : 0;
            for (int i = 0; i < halvings; ++i) {
                out.height = Half(out.height);
                out.width = Half(out.width);
            }
            if (s.pyramid == CvPyramidOperation::Up) {
                out.height <<= s.levels;
                out.width <<= s.levels;
            }
            break;
        }
        default:
            break;
    }
    return out;
}

std::string CvImageStepText(const CvImageStep& s) {
    switch (s.kind) {
        case CvImageStepKind::Contrast:
            return "CLAHE " + Setting(s.clip_limit) + " / " + std::to_string(s.tile_grid) +
                   (s.colour == CvContrastColour::EachChannel ? ", each channel" : "");
        case CvImageStepKind::Denoise:
            return "Denoise " + Number(s.strength) + " / " + Number(s.colour_strength) + ", patch " +
                   std::to_string(s.patch_size) + ", search " + std::to_string(s.search_size);
        case CvImageStepKind::Sharpen:
            return "Sharpen " + Setting(s.amount) + ", radius " + Setting(s.radius) +
                   (s.threshold > 0.0f ? ", threshold " + Number(s.threshold) : "");
        case CvImageStepKind::Edges: {
            const char* kept = s.edge_keep_image ? ", image kept" : "";
            if (s.edge_method == CvEdgeMethod::Canny)
                return "Edges (Canny " + Number(s.threshold1) + " / " + Number(s.threshold2) + ")" + kept;
            if (s.edge_method == CvEdgeMethod::Scharr)
                return std::string("Edges (Scharr") + EdgeDirectionSuffix(s) + ")" + kept;
            if (s.edge_method == CvEdgeMethod::LoG)
                return "Edges (LoG " + std::to_string(s.edge_kernel) + ", sigma " + Number(s.edge_sigma) + ")" + kept;
            if (s.edge_method == CvEdgeMethod::DoG)
                return "Edges (DoG " + Number(s.edge_sigma) + " / " + Number(s.edge_sigma2) + ")" + kept;
            if (s.edge_method == CvEdgeMethod::Custom) {
                FilterKernel k;
                const std::string size =
                    ResolveEdgeKernel(s, k) ? std::to_string(k.cols) + kTimes + std::to_string(k.rows) : "unreadable";
                return "Edges (custom " + size + (s.edge_custom_pair ? "" : ", one kernel") + EdgeDirectionSuffix(s) +
                       ")" + kept;
            }
            return std::string("Edges (") + EdgeName(s.edge_method) + " " + std::to_string(s.edge_kernel) +
                   EdgeDirectionSuffix(s) + ")" + kept;
        }
        case CvImageStepKind::Smooth: {
            const std::string k = std::to_string(s.kernel_size) + kTimes + std::to_string(s.kernel_size);
            if (s.smooth_method == CvSmoothMethod::Box) return "Box " + k;
            if (s.smooth_method == CvSmoothMethod::Median) return "Median " + k;
            return "Bilateral " + std::to_string(s.kernel_size) + ", sigmas " + Number(s.sigma_color) + " / " +
                   Number(s.sigma_space);
        }
        case CvImageStepKind::Warp: {
            std::string text = std::string("Warp (") + WarpName(s.warp_method) + (s.inverse && Polar(s.warp_method) ? ", inverse" : "") + ")";
            if (s.out_width > 0 || s.out_height > 0)
                text += " to " + (s.out_width > 0 ? std::to_string(s.out_width) : std::string("same")) + kTimes +
                        (s.out_height > 0 ? std::to_string(s.out_height) : std::string("same"));
            return text;
        }
        case CvImageStepKind::Filter: {
            static const char* kDirections[] = {"N", "NE", "E", "SE", "S", "SW", "W", "NW"};
            std::string text = std::string("Filter (") + FilterPresetName(s.filter_preset);
            FilterKernel k;
            if (Compass(s.filter_preset)) text += std::string(" ") + kDirections[static_cast<int>(s.filter_direction)];
            else if (ResolveFilterKernel(s, k)) text += " " + std::to_string(k.cols) + kTimes + std::to_string(k.rows);
            if (s.filter_output == CvFilterOutput::Absolute) text += ", absolute";
            if (s.filter_output == CvFilterOutput::Offset) text += ", around mid-grey";
            return text + ")";
        }
        case CvImageStepKind::Gabor: {
            // The wavelengths as they are read ("3.0" is 3); the typed text when they cannot be.
            std::vector<float> read;
            std::string unread, lengths;
            if (ReadWavelengths(s.gabor_wavelengths, read, unread))
                for (const float v : read) lengths += (lengths.empty() ? "" : " / ") + Number(v);
            else
                lengths = s.gabor_wavelengths;
            std::string text = "Gabor (" + std::to_string(s.gabor_orientations) +
                               (s.gabor_orientations == 1 ? " orientation" : " orientations") + ", wavelengths " + lengths;
            if (s.gabor_response == CvGaborResponse::Even) text += ", even";
            if (s.gabor_response == CvGaborResponse::Odd) text += ", odd";
            return text + ")" + (s.gabor_keep_image ? ", image kept" : "");
        }
        case CvImageStepKind::Pyramid: {
            const char* op = s.pyramid == CvPyramidOperation::Down ? "down"
                             : s.pyramid == CvPyramidOperation::Up ? "up" : "detail";
            return std::string("Pyramid ") + op + " " + std::to_string(s.levels);
        }
    }
    return "OpenCV step";
}

std::string ImageChangesKey(const image::ImageAugmentation& changes, const std::vector<CvImageStep>& cv_steps) {
    std::string key;
    for (const auto& op : changes.ops) {
        key += "|" + std::to_string(static_cast<int>(op.kind));
        for (float v : {static_cast<float>(op.height), static_cast<float>(op.width), static_cast<float>(op.padding),
                        op.probability, op.max_angle, static_cast<float>(op.interpolation), op.brightness, op.contrast,
                        op.saturation, op.hue, static_cast<float>(op.kernel_size), op.sigma,
                        static_cast<float>(op.morphology), static_cast<float>(op.erase_method),
                        static_cast<float>(op.cutout_size), op.scale_min, op.scale_max, op.ratio_min, op.ratio_max,
                        op.value, static_cast<float>(op.num_ops), static_cast<float>(op.magnitude), op.translate_x,
                        op.translate_y, op.zoom_min, op.zoom_max, op.shear_x_min, op.shear_x_max, op.shear_y_min,
                        op.shear_y_max, op.fill, op.distortion, op.noise_mean, op.clip ? 1.0f : 0.0f,
                        static_cast<float>(op.policy), static_cast<float>(op.magnitude_bins),
                        static_cast<float>(op.severity), static_cast<float>(op.mixture_width),
                        static_cast<float>(op.chain_depth), op.alpha}) {
            char number[32];
            std::snprintf(number, sizeof(number), ",%.9g", v);
            key += number;
        }
    }
    for (const auto& step : cv_steps)
        key += "|cv" + std::to_string(step.position) + CvImageStepIdentity(step).dump();
    return key;
}

nlohmann::json CvImageStepIdentity(const CvImageStep& s) {
    nlohmann::json j = {{"cv", static_cast<int>(s.kind)}};
    const auto f = [](float v) { return Number(v); };  // text: the same float is the same key everywhere
    switch (s.kind) {
        case CvImageStepKind::Contrast:
            j["clip_limit"] = f(s.clip_limit);
            j["tile_grid"] = s.tile_grid;
            j["colour"] = static_cast<int>(s.colour);
            break;
        case CvImageStepKind::Denoise:
            j["strength"] = f(s.strength);
            j["colour_strength"] = f(s.colour_strength);
            j["patch_size"] = s.patch_size;
            j["search_size"] = s.search_size;
            break;
        case CvImageStepKind::Sharpen:
            j["amount"] = f(s.amount);
            j["radius"] = f(s.radius);
            j["threshold"] = f(s.threshold);
            break;
        case CvImageStepKind::Edges:
            j["method"] = static_cast<int>(s.edge_method);
            j["threshold1"] = f(s.threshold1);
            j["threshold2"] = f(s.threshold2);
            j["kernel"] = s.edge_kernel;
            // Only where they are read, so the sets prepared before these settings keep their key.
            if (Gradient(s) && s.edge_direction != CvEdgeDirection::Magnitude)
                j["direction"] = static_cast<int>(s.edge_direction);
            if (s.edge_method == CvEdgeMethod::LoG || s.edge_method == CvEdgeMethod::DoG) j["sigma"] = f(s.edge_sigma);
            if (s.edge_method == CvEdgeMethod::DoG) j["sigma2"] = f(s.edge_sigma2);
            if (s.edge_method == CvEdgeMethod::Custom) {
                // The numbers applied, so "1,0" and "1 0" are one set.
                FilterKernel k;
                nlohmann::json values = nlohmann::json::array();
                if (ResolveEdgeKernel(s, k))
                    for (float v : k.values) values.push_back(f(v));
                j["custom_rows"] = k.rows;
                j["custom_kernel"] = values;
                j["custom_pair"] = s.edge_custom_pair;
            }
            if (s.edge_keep_image) j["keep_image"] = true;
            break;
        case CvImageStepKind::Smooth:
            j["method"] = static_cast<int>(s.smooth_method);
            j["kernel_size"] = s.kernel_size;
            // Older sets silently used smaller kernels for just these requests.
            // A cache hit can precede validation, even for a now-invalid median.
            if ((s.smooth_method == CvSmoothMethod::Box && s.kernel_size > 31) ||
                (s.smooth_method == CvSmoothMethod::Median && s.kernel_size > 255))
                j["smooth_version"] = 2;
            j["sigma_color"] = f(s.sigma_color);
            j["sigma_space"] = f(s.sigma_space);
            break;
        case CvImageStepKind::Warp: {
            j["method"] = static_cast<int>(s.warp_method);
            j["interpolation"] = static_cast<int>(s.interpolation);
            nlohmann::json source = nlohmann::json::array(), target = nlohmann::json::array();
            for (int i = 0; i < 8; ++i) {
                source.push_back(f(s.source_points[i]));
                target.push_back(f(s.target_points[i]));
            }
            j["source"] = source;
            j["target"] = target;
            j["center"] = {f(s.center_x), f(s.center_y)};
            j["max_radius"] = f(s.max_radius);
            j["inverse"] = s.inverse;
            j["out"] = {s.out_width, s.out_height};
            break;
        }
        case CvImageStepKind::Filter: {
            // The numbers applied, so a preset and the same kernel typed agree.
            FilterKernel k;
            nlohmann::json values = nlohmann::json::array();
            if (ResolveFilterKernel(s, k))
                for (float v : k.values) values.push_back(f(v));
            j["rows"] = k.rows;
            j["kernel"] = values;
            j["border"] = static_cast<int>(s.filter_border);
            j["output"] = static_cast<int>(s.filter_output);
            break;
        }
        case CvImageStepKind::Gabor: {
            // The filters applied, so "4, 8" and "4 8" are one set.
            std::vector<GaborFilter> bank;
            nlohmann::json filters = nlohmann::json::array();
            if (DescribeGaborBank(s, bank))
                for (const auto& g : bank) filters.push_back({f(g.degrees), f(g.wavelength)});
            j["filters"] = filters;
            j["bandwidth"] = f(s.gabor_bandwidth);
            j["aspect"] = f(s.gabor_aspect);
            j["response"] = static_cast<int>(s.gabor_response);
            if (s.gabor_keep_image) j["keep_image"] = true;
            break;
        }
        case CvImageStepKind::Pyramid:
            j["operation"] = static_cast<int>(s.pyramid);
            j["levels"] = s.levels;
            break;
    }
    j["text"] = CvImageStepText(s);
    return j;
}

std::string ImageOpText(const image::ImageOp& op) {
    using K = image::ImageOpKind;
    static const char* kMorphology[] = {"Erode", "Dilate", "Open", "Close", "Gradient", "Top hat", "Black hat"};
    const std::string size = std::to_string(op.width) + " \xC3\x97 " + std::to_string(op.height);
    const std::string kernel = std::to_string(op.kernel_size) + " \xC3\x97 " + std::to_string(op.kernel_size);
    switch (op.kind) {
        case K::CenterCrop: return "Center Crop " + size;
        case K::RandomCrop: return "Random Crop " + size;
        case K::HorizontalFlip: return "Horizontal Flip (p " + Number(op.probability) + ")";
        case K::VerticalFlip: return "Vertical Flip (p " + Number(op.probability) + ")";
        case K::Rotate: return "Rotate up to " + Number(op.max_angle) + " degrees";
        case K::ColorJitter: return "Color Jitter";
        case K::GaussianBlur: return "Gaussian Blur " + kernel + ", sigma " + Number(op.sigma);
        case K::Grayscale: return "Grayscale";
        case K::Morphology: {
            const int m = static_cast<int>(op.morphology);
            return std::string(m >= 0 && m < 7 ? kMorphology[m] : "Morphology") + " " + kernel;
        }
        case K::Erase: return op.erase_method == image::EraseMethod::Cutout ? "Cutout" : "Random Erasing";
        case K::RandAugment: return "RandAugment (" + std::to_string(op.num_ops) + " ops, magnitude " + std::to_string(op.magnitude) + ")";
        case K::RandomResizedCrop:
            return "Random Resized Crop " + size + ", area " + Number(op.scale_min * 100.0f) + "\xE2\x80\x93" +
                   Number(op.scale_max * 100.0f) + " %, aspect " + Number(op.ratio_min) + "\xE2\x80\x93" + Number(op.ratio_max) +
                   (op.interpolation == image::Interpolation::Nearest ? ", nearest" : "");
        case K::RandomAffine: {
            std::string text = "Random Affine: up to " + Number(op.max_angle) + " degrees, shift " +
                               Number(op.translate_x * 100.0f) + " % / " + Number(op.translate_y * 100.0f) + " %, scale " +
                               Number(op.zoom_min) + "\xE2\x80\x93" + Number(op.zoom_max);
            if (op.shear_x_min != 0.0f || op.shear_x_max != 0.0f || op.shear_y_min != 0.0f || op.shear_y_max != 0.0f)
                text += ", shear " + Number(op.shear_x_min) + "\xE2\x80\x93" + Number(op.shear_x_max) + " / " +
                        Number(op.shear_y_min) + "\xE2\x80\x93" + Number(op.shear_y_max) + " degrees";
            return text;
        }
        case K::RandomPerspective:
            return "Random Perspective (distortion " + Number(op.distortion) + ", p " + Number(op.probability) + ")";
        case K::GaussianNoise:
            return "Gaussian Noise (mean " + Number(op.noise_mean) + ", sigma " + Number(op.sigma) +
                   (op.clip ? ", clipped to 0\xE2\x80\x93" "1)" : ")");
        case K::RandomGrayscale: return "Random Grayscale (p " + Number(op.probability) + ")";
        case K::AutoAugment: {
            static const char* kPolicies[] = {"ImageNet", "CIFAR-10", "SVHN"};
            const int p = static_cast<int>(op.policy);
            return std::string("AutoAugment, ") + (p >= 0 && p < 3 ? kPolicies[p] : "?") + " policy";
        }
        case K::TrivialAugment: return "TrivialAugment (" + std::to_string(op.magnitude_bins) + " bins)";
        case K::AugMix:
            return "AugMix (severity " + std::to_string(op.severity) + ", " + std::to_string(op.mixture_width) +
                   (op.mixture_width == 1 ? " chain)" : " chains)");
    }
    return "transform";
}

std::string FixedImageStepText(const FixedImageStep& step) {
    if (const auto* cv_step = std::get_if<CvImageStep>(&step)) return CvImageStepText(*cv_step);
    return ImageOpText(std::get<image::ImageOp>(step));
}

std::vector<FixedImageStep> MergeImageSteps(const image::ImageAugmentation& compiled,
                                            const std::vector<CvImageStep>& cv_steps) {
    std::vector<FixedImageStep> steps;
    size_t next = 0;
    for (size_t i = 0; i <= compiled.ops.size(); ++i) {
        for (; next < cv_steps.size() && cv_steps[next].position <= i; ++next) steps.emplace_back(cv_steps[next]);
        if (i < compiled.ops.size()) steps.emplace_back(compiled.ops[i]);
    }
    for (; next < cv_steps.size(); ++next) steps.emplace_back(cv_steps[next]);
    return steps;
}

ImageChannelLayout ChannelLayoutAfter(const FixedImageStep& step, const ImageChannelLayout& input,
                                      size_t output_channels) {
    if (const auto* cv = std::get_if<CvImageStep>(&step); cv && cv->kind == CvImageStepKind::Edges) {
        if (!cv->edge_keep_image && output_channels == 1) return {{"edges"}, 0};
        if (output_channels == input.names.size() + 1) {  // the image kept, the edge map added
            ImageChannelLayout layout = input;
            layout.names.push_back("edges");
            return layout;
        }
    }
    if (const auto* cv = std::get_if<CvImageStep>(&step); cv && cv->kind == CvImageStepKind::Gabor) {
        // The image when kept, then one named channel per filter.
        ImageChannelLayout layout = cv->gabor_keep_image ? input : ImageChannelLayout{};
        for (auto& name : GaborChannelNames(*cv)) layout.names.push_back(std::move(name));
        if (layout.names.size() == output_channels) return layout;
    }
    // A step that keeps the count changes pixels, not what the channels are.
    if (output_channels == input.names.size()) return input;
    // Another count: grey for one channel, else numbered. No colour picture is known.
    if (output_channels == 3) return {{"channel 1", "channel 2", "channel 3"}, 0};
    return DecodedChannelLayout(output_channels);
}

ImageChannelLayout CompiledImageChannels(const image::ImageAugmentation& compiled,
                                         const std::vector<CvImageStep>& cv_steps,
                                         const image::ImageShape& decoded) {
    image::ImageShape shape = decoded;
    ImageChannelLayout layout = DecodedChannelLayout(decoded.channels);
    for (const auto& step : MergeImageSteps(compiled, cv_steps)) {
        if (const auto* op = std::get_if<image::ImageOp>(&step)) shape = image::ImageShapeAfter(*op, shape);
        else shape = CvImageShapeAfter(std::get<CvImageStep>(step), shape);
        layout = ChannelLayoutAfter(step, layout, shape.channels);
    }
    return layout;
}

image::ImageShape CompiledImageShape(const image::ImageAugmentation& compiled,
                                     const std::vector<CvImageStep>& cv_steps, const image::ImageShape& decoded) {
    image::ImageShape shape = decoded;
    for (const auto& step : MergeImageSteps(compiled, cv_steps)) {
        if (const auto* op = std::get_if<image::ImageOp>(&step)) shape = image::ImageShapeAfter(*op, shape);
        else shape = CvImageShapeAfter(std::get<CvImageStep>(step), shape);
    }
    return shape;
}

}  // namespace cyxwiz
