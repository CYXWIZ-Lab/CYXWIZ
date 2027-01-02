#pragma once

// Explore > Samples for images (TOFIX178 1.3e): what an image has to show in
// the grid, the list and the viewer, from the index table's rows. Also what a
// Plot node's images are picked with. Pure data in and out.

#include "sample_gallery_presentation.h"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz::image_gallery {

// One image, from the index table.
struct Row {
    std::string path, file;
    int label = -1;
    int width = -1, height = -1;  // -1 when unreadable
    int channels = -1;
    int64_t bytes = 0;
    bool readable = true;
    // From the index's quality columns, once quality is measured.
    bool measured = false;
    float blur = 0.0f, brightness = 0.0f, contrast = 0.0f;
    std::string verdict{};        // "" passes, else "blurry, low contrast"
    std::string duplicate_of{};   // the kept image's file name
};

class Pictures : public samples::Source {
public:
    Pictures() : Pictures({}, {}) {}
    // `class_names`: by class index (display names). `parts`: each image's
    // part of the graph's split, when it has one.
    Pictures(std::vector<Row> rows, const std::vector<std::string>& class_names,
             std::optional<samples::Category> parts = {});

    const char* One() const override { return "image"; }
    const char* Many() const override { return "images"; }
    size_t Count() const override { return rows_.size(); }
    std::string_view File(size_t row) const override { return rows_[row].file; }
    std::string Path(size_t row) const override { return rows_[row].path; }
    const std::vector<samples::Category>& Categories() const override { return categories_; }
    const std::vector<samples::Check>& Checks() const override { return checks_; }
    uint32_t Flags(size_t row) const override { return flags_[row]; }
    const std::vector<samples::Column>& Columns() const override;
    std::string Cell(size_t row, size_t column) const override;
    double Rank(size_t row, size_t column) const override;
    const std::vector<samples::Order>& Orders() const override { return orders_; }
    std::string Size(size_t row) const override;  // "1023 x 768" (a times sign), "unreadable"
    samples::Facts Detail(size_t row) const override;

    const std::vector<Row>& Rows() const { return rows_; }
    bool Measured() const { return measured_; }  // quality is measured: its checks and orders apply

private:
    std::vector<Row> rows_;
    std::vector<uint32_t> flags_;
    std::vector<samples::Category> categories_;  // the class, then the part
    std::vector<samples::Check> checks_;
    std::vector<samples::Order> orders_;
    bool measured_ = false;
};

}  // namespace cyxwiz::image_gallery
