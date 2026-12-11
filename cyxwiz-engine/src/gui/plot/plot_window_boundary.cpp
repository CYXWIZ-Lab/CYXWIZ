// The Plot window's decision boundary (TOFIX134, decision boundary slice S1,
// approved mockup 2026-12-09): the fitted model is run on a grid off the UI
// thread (decision_boundary_source.h); the heading says what is drawn, View
// and Shading sit in the plot's toolbar, and the side holds the model, the
// two features, what the others are held at, the grid, the rows on top and
// the links. The drawing itself is PlotView's (plot_view_boundary.cpp).

#include "plot_window.h"

#include "../ui_buttons.h"
#include "../ui_fonts.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/engine_config.h"
#include "../../core/plot/plot_export.h"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <string>

namespace cyxwiz::plot {

BoundaryDefaults UserBoundaryDefaults() {
    const core::StudioConfig studio = core::EngineConfig::Instance().GetStudio();
    BoundaryDefaults d;
    d.grid = studio.plot_boundary_grid;
    d.probability = studio.plot_boundary_probability;
    d.test_rows = studio.plot_boundary_test_rows;
    d.pca_map = studio.plot_boundary_pca_map;
    d.held_row = studio.plot_boundary_held_row;
    d.only_wrong = studio.plot_boundary_only_wrong;
    return d;
}

void DrawPlotBanner(const ImVec4& tint, const std::function<void()>& body) {
    const ui::Tokens& t = ui::CurrentTokens();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ui::WithAlpha(tint, 0.12f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, t.rounding_card);
    ImGui::BeginChild("##plot_banner", ImVec2(0, 0), ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_AlwaysUseWindowPadding);
    body();
    ImGui::EndChild();
    ImGui::PopStyleVar();
    ImGui::PopStyleColor();
}

void DrawNetworkBanner(NetworkBanner banner, const std::string& not_trained, const std::function<void()>& train,
                       const std::function<void()>& run_test) {
    const ui::Tokens& t = ui::CurrentTokens();
    const auto words = [](const char* text) {
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted(text);
        ImGui::PopTextWrapPos();
    };
    switch (banner) {
        case NetworkBanner::None:
            return;
        case NetworkBanner::NotTrained:
            DrawPlotBanner(t.warning, [&]() {
                words(not_trained.c_str());
                if (train) {
                    if (ui::PrimaryButton("Train##plot_train")) train();
                    if (ImGui::IsItemHovered()) ui::Tooltip("Trains the graph; its decision boundary is then drawn here.");
                }
            });
            return;
        case NetworkBanner::Changed:
            // D3: the model drawn is the one trained; the graph changed since.
            DrawPlotBanner(t.warning, [&]() {
                words("The graph changed after this model was trained: the plot shows the model as it was trained.");
                if (train) {
                    if (ui::SecondaryButton("Train again##plot_train_again")) train();
                    if (ImGui::IsItemHovered())
                        ui::Tooltip("Trains the graph as it is now; the plot then draws the new model.");
                }
            });
            return;
        case NetworkBanner::NotTested:
            // D3: before a test the dots are a training sample.
            DrawPlotBanner(t.info, [&]() {
                words("No test rows yet: the dots are a sample of the training rows. Run Test draws the test rows and "
                      "rings the wrong ones.");
                if (run_test) {
                    if (ui::SecondaryButton("Run Test##plot_run_test")) run_test();
                    if (ImGui::IsItemHovered())
                        ui::Tooltip("Tests this model on the graph's test rows (Train > Test > Run Test); the plot then "
                                    "draws them.");
                }
            });
            return;
    }
}

void PlotWindow::SetBoundarySource(std::shared_ptr<const BoundarySource> source) {
    boundary_ = std::move(source);
    // An open confusion matrix follows the new test rows.
    if (confusion_ && confusion_->visible) {
        if (CanOpenBoundaryConfusion()) OpenBoundaryConfusion();
        else confusion_->visible = false;
    }
}

void PlotWindow::SetBoundaryLink(const std::string& model_node, bool reading) {
    boundary_link_ = model_node;
    boundary_reading_ = reading;
}

bool PlotWindow::CanOpenBoundaryConfusion() const {
    if (!boundary_ || !boundary_->test_rows || boundary_->target_column.empty() || boundary_->test_prediction_column.empty())
        return false;
    const auto& schema = *boundary_->test_rows->schema();
    return schema.GetFieldIndex(boundary_->target_column) >= 0 && schema.GetFieldIndex(boundary_->test_prediction_column) >= 0;
}

void PlotWindow::OpenBoundaryConfusion() {
    if (!CanOpenBoundaryConfusion()) return;
    if (!confusion_) confusion_ = std::make_unique<PlotWindow>(id_ + "_confusion");
    PlotSpec cm;
    cm.kind = Kind::Confusion;
    cm.x_column = boundary_->target_column;
    cm.y_columns = {boundary_->test_prediction_column};
    cm.title = "Confusion matrix \xC2\xB7 " + boundary_->test_node;
    // The spec first: with its columns chosen, the table keeps them.
    confusion_->SetSpec(cm);
    confusion_->SetArrowTable(boundary_->test_node, boundary_->test_rows);
}

const BoundaryMap* PlotWindow::ShownBoundary() const {
    if (!view_.HasData() || !view_.Data().problem.empty() || view_.Data().spec.kind != Kind::DecisionBoundary) return nullptr;
    return view_.Data().boundary.get();
}

void PlotWindow::RebuildBoundary() {
    if (busy_) {  // run again when the running job is done
        dirty_ = true;
        return;
    }
    busy_ = true;
    dirty_ = false;
    boundary_retry_at_ = -1.0;
    // The model runs on the device chosen for this thread (ArrayFire's is per thread).
    job_ = std::async(std::launch::async, [spec = spec_, source = boundary_, settings = ResolveBoundarySettings(spec_, UserBoundaryDefaults()),
                                           stop = stop_, device = CaptureComputeDevice()]() {
        device();
        return PrepareDecisionBoundary(spec, source ? *source : BoundarySource{}, settings, [stop]() { return stop->load(); });
    });
}

void PlotWindow::DrawBoundaryHeading() {
    const ui::Tokens& t = ui::CurrentTokens();
    const BoundaryMap* m = ShownBoundary();
    ImGui::PushTextWrapPos(0.0f);
    {
        ui::FontScope heading(ui::Font::Medium);
        ImGui::TextUnformatted(m ? m->header.c_str() : "Decision boundary");
    }
    if (m) {
        ImGui::TextColored(t.text_dim, "%s%s", m->summary.c_str(), busy_ ? " \xC2\xB7 drawing..." : "");
        if (!m->notice.empty()) ImGui::TextColored(t.warning, "%s", m->notice.c_str());
    } else if (busy_) {
        ImGui::TextColored(t.text_dim, "Running the model on the grid...");
    }
    ImGui::PopTextWrapPos();
}

void PlotWindow::DrawBoundaryViews() {
    const ui::Tokens& t = ui::CurrentTokens();
    const BoundaryMap* m = ShownBoundary();
    const bool many = m && m->features > 2;
    bool changed = false;
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(t.text_dim, "View");
    ImGui::SameLine();
    static const char* const kViews[] = {"Slice", "PCA map"};
    int view = ResolveBoundarySettings(spec_, UserBoundaryDefaults()).view == BoundaryView::PcaMap && many ? 1 : 0;
    ImGui::BeginDisabled(!many);
    if (ui::SegmentedControl("##boundary_view", kViews, 2, &view)) {
        spec_.boundary_view = view == 1 ? 2 : 1;
        view_.RequestFit();
        changed = true;
    }
    ImGui::EndDisabled();
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        ui::Tooltip(many ? "Slice: the model over two features, the others held. PCA map: the rows by their two widest "
                           "directions, coloured by the predicted class (a map of the rows, not a boundary)."
                         : "The model has 2 features: the slice is the exact boundary.");
    if (view == 0) {
        ImGui::SameLine();
        ImGui::AlignTextToFramePadding();  // on the toggle's line, as View
        ImGui::TextColored(t.text_dim, "Shading");
        ImGui::SameLine();
        static const char* const kShading[] = {"Class", "Probability"};
        // The shading drawn (a model without probabilities draws classes,
        // whatever was asked), else the one asked for while it draws.
        const BoundarySettings resolved = ResolveBoundarySettings(spec_, UserBoundaryDefaults());
        const BoundaryShading in_use = m ? m->shading : resolved.shading;
        int shading = in_use == BoundaryShading::Probability ? 1 : 0;
        if (ui::SegmentedControl("##boundary_shading", kShading, 2, &shading)) {
            spec_.boundary_shading = shading == 1 ? 2 : 1;
            changed = true;
        }
        if (ImGui::IsItemHovered()) {
            const std::string why = m && !m->no_probabilities.empty()
                                        ? "\n\nThis model draws classes: " + m->no_probabilities + "."
                                        : std::string();
            ui::Tooltip(("Class: every cell in its predicted class's colour. Probability: strong where the model is sure, "
                         "close to the background near a tie (models without probabilities draw classes)." + why)
                            .c_str());
        }
    }
    if (changed) Rebuild();
}

bool PlotWindow::DrawBoundarySettings(float w) {
    const ui::Tokens& t = ui::CurrentTokens();
    const BoundaryMap* m = ShownBoundary();
    bool changed = false;
    const auto heading = [&](const char* text) {
        ImGui::Spacing();
        ImGui::TextColored(t.text_dim, "%s", text);
    };
    ImGui::PushTextWrapPos(0.0f);

    heading("MODEL");
    if (m) {
        ImGui::TextUnformatted(m->model_kind.c_str());
        // A result on disk is read as a sample: the rows it holds, then how many were read.
        const std::string fitted_on =
            m->fit_rows_of ? Thousands(static_cast<long long>(m->fit_rows_of)) + " rows (a sample of " +
                                 Thousands(static_cast<long long>(m->fit_rows)) + " read)"
                           : Thousands(static_cast<long long>(m->fit_rows)) + " rows";
        ImGui::TextColored(t.text_dim, "from node %s \xC2\xB7 fitted on %s", m->model_name.c_str(), fitted_on.c_str());
        if (boundary_ && !boundary_->test_node.empty())
            ImGui::TextColored(t.text_dim, "tested by %s", boundary_->test_node.c_str());
    } else if (!boundary_ && !boundary_link_.empty()) {
        // Linked, not drawn yet: the model's name, and whether it is being read.
        ImGui::TextColored(t.text_dim, "from node %s", boundary_link_.c_str());
        ImGui::TextColored(t.text_dim, "%s",
                           boundary_reading_ ? "Reading the model and its rows..." : "Not drawn yet.");
    } else if (!boundary_) {
        ImGui::PushStyleColor(ImGuiCol_Text, t.text_dim);
        ImGui::PushTextWrapPos(0.0f);
        ImGui::TextUnformatted("Link this Plot to a classifier's Model output or to a network's output layer to draw "
                               "its decision boundary.");
        ImGui::PopTextWrapPos();
        ImGui::PopStyleColor();
    } else {
        ImGui::TextColored(t.text_dim, "%s", boundary_->model_node.c_str());
    }
    if (m && !m->before_model.empty()) {
        // Steps that fit before the model (a scaler): how the axes read.
        heading("BEFORE THE MODEL");
        ImGui::TextUnformatted(m->before_model.c_str());
        ImGui::TextColored(m->scaled_axes ? t.warning : t.text_dim, "%s", m->before_note.c_str());
    }

    const BoundarySettings resolved = ResolveBoundarySettings(spec_, UserBoundaryDefaults());
    const bool pca = m && m->view == BoundaryView::PcaMap;
    if (pca) {
        heading("AXES");
        ImGui::TextColored(t.text_dim, "PC1 and PC2 of all %zu features, scaled", m->features);
    } else if (m) {
        heading("FEATURES");
        // X and Y: two of the model's features.
        // The features asked for (a pick not drawn yet counts), else the ones drawn.
        const auto asked_x = [&]() { return spec_.x_column.empty() ? m->x_feature : spec_.x_column; };
        const auto asked_y = [&]() { return spec_.y_columns.empty() || spec_.y_columns.front().empty() ? m->y_feature
                                                                                                         : spec_.y_columns.front(); };
        const auto pick = [&](const char* label, const char* id, bool is_x) {
            const std::string current = is_x ? asked_x() : asked_y();
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(label);
            ImGui::SameLine();
            ImGui::SetNextItemWidth(std::max(60.0f, ImGui::GetContentRegionAvail().x));
            if (!ImGui::BeginCombo(id, current.c_str())) return;
            for (const auto& f : m->feature_names) {
                if (!ImGui::Selectable(f.c_str(), f == current) || f == current) continue;
                // Picking the feature on the other axis swaps the two.
                std::string x = asked_x(), y = asked_y();
                if (is_x) {
                    if (f == y) y = x;
                    x = f;
                } else {
                    if (f == x) x = y;
                    y = f;
                }
                spec_.x_column = x;
                spec_.y_columns.assign(1, y);
                changed = true;
            }
            ImGui::EndCombo();
        };
        pick("X", "##boundary_x", true);
        pick("Y", "##boundary_y", false);

        if (m->features > 2) {
            heading("THE OTHERS HELD AT");
            static const char* const kHeld[] = {"Median", "A row"};
            int held = resolved.held == BoundaryHeld::Row ? 1 : 0;
            if (ui::SegmentedControl("##boundary_held", kHeld, 2, &held)) {
                spec_.boundary_held = held == 1 ? 2 : 1;
                spec_.boundary_held_values.clear();
                changed = true;
            }
            if (ImGui::IsItemHovered())
                ui::Tooltip("Median: each feature not on X or Y at its median over the rows the model was fitted on. "
                            "A row: at one training row's values; type a value to change one.");
            // A label column as wide as the longest name (at most half the
            // side); a longer name puts its field on the next line.
            const float x0 = ImGui::GetCursorPosX();
            const float gap = ImGui::GetStyle().ItemSpacing.x;
            float label_col = ImGui::CalcTextSize("Training row").x;
            for (const auto& held_feature : m->held) label_col = std::max(label_col, ImGui::CalcTextSize(held_feature.first.c_str()).x);
            label_col = std::min(label_col + gap * 2.0f, w * 0.5f);
            const float buttons = 2.0f * (ImGui::GetFrameHeight() + gap);
            const auto label = [&](const std::string& text) {
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted(text.c_str());
                if (ImGui::CalcTextSize(text.c_str()).x + gap <= label_col) ImGui::SameLine(x0 + label_col);
                return std::max(50.0f, w - (ImGui::GetCursorPosX() - x0) - buttons);  // the field's width
            };
            const bool at_row = ResolveBoundarySettings(spec_, UserBoundaryDefaults()).held == BoundaryHeld::Row;
            if (at_row) {
                const float field_w = label("Training row");
                int row = static_cast<int>(std::max<size_t>(1, spec_.boundary_held_row));
                const size_t table_rows = boundary_ && boundary_->fit_rows ? static_cast<size_t>(boundary_->fit_rows->num_rows()) : m->fit_rows;
                const int rows = static_cast<int>(std::max<size_t>(1, table_rows));
                if (ui::NumberField("##boundary_row", &row, 1, rows, 1, field_w,
                                    "The training row (its place in the table) whose values the other features take")) {
                    spec_.boundary_held_row = static_cast<size_t>(row);
                    spec_.boundary_held_values.clear();
                    changed = true;
                }
            }
            ImGui::BeginDisabled(!at_row);
            for (const auto& [name, value] : m->held) {
                double v = value;
                ui::NumberFieldOptions o;
                o.format = "%.4g";
                o.width = label(name);
                // - / + move by about a tenth of the value's size (0.1 for 4.48, 1 for 47.8).
                o.step = v != 0.0 && std::isfinite(v) ? std::pow(10.0, std::floor(std::log10(std::fabs(v))) - 1.0) : 0.1;
                o.hint = "The value this feature is held at while X and Y vary";
                if (ui::NumberField(("##held_" + name).c_str(), &v, o)) {
                    auto& values = spec_.boundary_held_values;
                    auto it = std::find_if(values.begin(), values.end(), [&](const auto& kv) { return kv.first == name; });
                    if (it != values.end()) it->second = v;
                    else values.push_back({name, v});
                    changed = true;
                }
            }
            ImGui::EndDisabled();
        }

        heading("GRID");
        ImGui::AlignTextToFramePadding();
        ImGui::TextUnformatted("Points a side");
        ImGui::SameLine();
        int grid = resolved.grid;
        if (ui::NumberField("##boundary_grid", &grid, kBoundaryGridMin, kBoundaryGridMax, 50, 60.0f,
                            "Grid points along each axis; the model runs on every one")) {
            spec_.boundary_grid = grid;
            changed = true;
        }
        ImGui::TextColored(t.text_dim, "%d to %d; %s grid points", kBoundaryGridMin, kBoundaryGridMax,
                           Thousands(static_cast<long long>(resolved.grid) * resolved.grid).c_str());
    }

    if (m || boundary_) {
        heading("ROWS ON TOP");
        static const char* const kRows[] = {"Test rows", "Training sample"};
        int rows = resolved.rows == BoundaryRowsOnTop::Training ? 1 : 0;
        if (ui::SegmentedControl("##boundary_rows", kRows, 2, &rows, w)) {
            spec_.boundary_rows = rows == 1 ? 2 : 1;
            changed = true;
        }
        const bool network = boundary_ && boundary_->trained;
        if (ImGui::IsItemHovered())
            ui::Tooltip(network ? "Test rows: the rows Run Test ran this model on, the wrong ones ringed. Training sample: "
                                  "up to 400 of the rows it was trained on."
                                : "Test rows: the rows a Classic Model Predictor ran this model on, the wrong ones ringed. "
                                  "Training sample: up to 400 of the rows it was fitted on.");
        if (boundary_ && !boundary_->test_rows)
            ui::TextWrapAnywhere(network ? "No test rows: Run Test on this model, and its test rows are drawn."
                                         : "No test rows: link the Model output into a Classic Model Predictor that "
                                           "reads other rows, then Refresh.",
                                 t.text_dim);
        bool only_wrong = resolved.only_wrong;
        if (ImGui::Checkbox("Only the wrong rows", &only_wrong)) {
            spec_.boundary_only_wrong = only_wrong ? 2 : 1;
            changed = true;
        }
    }

    if (boundary_ && !boundary_->test_dataset.empty() && on_open_dataset) {
        ImGui::Spacing();
        if (ui::LinkButton("Open the test results")) on_open_dataset(boundary_->test_dataset);
        if (ImGui::IsItemHovered()) ui::Tooltip("The test rows with the model's predictions, in Data Studio");
    }
    if (CanOpenBoundaryConfusion()) {
        if (ui::LinkButton("Open the confusion matrix")) {
            OpenBoundaryConfusion();
            confusion_->Focus();  // shown and brought to the front
        }
        if (ImGui::IsItemHovered())
            ui::Tooltip("The test rows' true class against the model's prediction, in its own Plot window "
                        "(the predictor's columns; nothing is added to the canvas)");
    }
    ImGui::PopTextWrapPos();
    ImGui::Spacing();
    if (ui::SecondaryButton("Plot with Python (copy script)", m != nullptr, "Draw the plot first", ui::ButtonSize::Small, w)) {
        const std::string script = BoundaryScript();
        if (!script.empty()) ImGui::SetClipboardText(script.c_str());
    }
    return changed;
}

std::string PlotWindow::BoundaryScript() const {
    const BoundaryMap* m = ShownBoundary();
    if (!m) return "";
    std::vector<std::string> colours;
    for (size_t i = 0; i < m->classes.size(); ++i) {
        const ImVec4 c = view_.DrawnColour(i);
        colours.push_back(HexColour(c.x, c.y, c.z));
    }
    return BoundaryPythonScript(*m, m->header, colours);
}

}  // namespace cyxwiz::plot
