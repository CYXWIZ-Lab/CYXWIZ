#pragma once

// The Columns page of the Data Input's window (TOFIX222): draws
// core/data_columns_presentation.h. It holds what the user chose until Apply,
// and looks at the cells once for each state of the data, on a worker: in the
// table when it is loaded as the window is set, else in the start of its file.
// What Apply finds in the cells is read by data_input_table_check.h.

#include "../core/data_columns_presentation.h"
#include "../core/graph_compiler.h"  // AudioPreprocessingConfig
#include "../core/table_head.h"

#include <chrono>
#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace gui {

struct MLNode;
struct TableCheckPlan;
class NodeEditor;

class DataInputColumnsPage {
public:
    using Parameters = std::map<std::string, std::string>;

    // What the window is set to read.
    struct Source {
        std::string dataset;           // the loaded table; empty: the data is not loaded as the window is set
        cyxwiz::TableHeadSource file;  // its path empty: the file has no rows to read before it is loaded
        std::string unread;            // what to do when there is neither
        // A folder of files: what each of its columns holds, by name.
        std::vector<std::pair<std::string, std::string>> folder;
        std::optional<cyxwiz::SetColumns> fixed;  // the columns a use on the Source tab reads
        std::string fixed_note;
        std::string label_note;  // why the label is not chosen here
        std::string time_column;
        bool can_leave = true;  // the load can leave columns in the file
        std::shared_ptr<const cyxwiz::DatasetProfile> profile;

        bool operator==(const Source&) const = default;
    };

    explicit DataInputColumnsPage(const Parameters& parameters);
    ~DataInputColumnsPage();

    // The node's choices again; what was not applied is dropped.
    void Restore(const Parameters& parameters);
    // The same, with `saved` as what was changed since.
    void Show(const Parameters& parameters, cyxwiz::data_columns_view::SavedColumns saved);

    // As the page has them, applied or not.
    const cyxwiz::data_columns_view::SavedColumns& Saved() const { return facts_.saved; }
    bool Changed() const { return !(facts_.saved == node_); }
    // The label, the event, the columns to read and those read as the file has
    // them are the load's as well.
    bool ChangesLoad() const;
    std::vector<std::string> AsWritten() const;  // ColumnsReadAsWritten, of the page's types
    // KeepColumnsThere on the page's choices.
    bool KeepColumnsThere(const std::vector<std::string>& there, const std::vector<std::string>& needed);
    // Writes what was changed on the page, and nothing else.
    void Write(Parameters& parameters);

    // What Apply checks the loaded table with (data_input_table_check.h); null
    // when no column needs it. With `again`, also when the last check holds.
    std::shared_ptr<const TableCheckPlan> CheckPlan(bool again) const;
    // What it found in all, for the strip above the tabs.
    const cyxwiz::data_columns_view::ColumnsView& View() const { return view_; }
    bool Checking() const { return facts_.checking; }

    // Whether the data, the graph or the node are to be read again.
    bool Due() const;
    void Follow(const Source& source, const MLNode& node, NodeEditor* editor);
    // The names of the data's columns, once after each look that found some.
    std::vector<std::string> TakeNames() { return std::exchange(new_names_, {}); }

    void Render();

private:
    using Clock = std::chrono::steady_clock;
    struct Look;
    struct FileCheck;

    // Whether the file is not as it was looked at.
    bool FileChanged();
    void StartLook(const std::string& state);
    bool TakeLook();
    // What of the facts comes from the graph, in one text.
    std::string ReadGraph(const MLNode& node, const NodeEditor* editor);
    // And what it makes of the Sound columns.
    std::string ReadSounds(const MLNode& node, const NodeEditor* editor);
    void BuildView();
    void BuildCard();
    void Edited();
    void FilterRows();

    void RenderAbove();
    void RenderRows(float height);
    void RenderRow(const cyxwiz::data_columns_view::ColumnRow& row, float width, float height);
    void RenderPicker();
    bool RenderSettings(const cyxwiz::data_columns_view::ColumnCard& card, const cyxwiz::data_columns_view::ColumnRow& row, float labels);
    bool RenderFound(const cyxwiz::data_columns_view::ColumnCard& card, const cyxwiz::data_columns_view::ColumnRow& row, float labels);
    void RenderEvent();

    Source source_;
    Parameters read_from_;  // the node's parameters the choices were read from
    cyxwiz::data_columns_view::SavedColumns node_;
    std::vector<std::string> problems_;
    cyxwiz::data_columns_view::ColumnsFacts facts_;
    cyxwiz::data_columns_view::ColumnsView view_;
    std::vector<size_t> shown_;  // the rows the search leaves
    std::string how_found_;
    char search_[128] = {};
    std::optional<size_t> open_;  // the look of the row whose type is being chosen
    cyxwiz::data_columns_view::ColumnCard card_;  // of that row
    bool turned_ = false;         // a Use box was clicked in this frame
    float below_ = 0.0f;          // the height of what is under the rows, as last drawn

    std::string graph_;      // what the view was built from of the graph
    int loader_ = -1;        // the Data Loader that reads its columns as they are; -1: none
    std::optional<cyxwiz::AudioPreprocessingConfig> feature_;  // of facts_.feature
    // A link of the card was pressed: the next Follow has the canvas.
    int show_node_ = -1;
    std::string add_for_;  // the Sound column that gets a Mel Spectrogram; empty: none
    std::string looked_at_;  // the state of the data the look is of
    std::shared_ptr<Look> look_;
    cyxwiz::data_columns_view::FileLooks read_;  // what the last look found; facts_.looks are made of it
    std::vector<std::string> as_written_;        // with these columns as they are written
    std::optional<std::string> file_stamp_;  // the file's size and time when it was looked at
    std::shared_ptr<FileCheck> file_check_;
    std::string look_problem_;
    std::vector<std::string> new_names_;
    Clock::time_point followed_{};

    // The time and the event column of the loaded table, checked once a choice.
    struct EventCheck {
        std::string of, summary, problem;
        bool missing = false;
    };
    EventCheck event_;
};

}  // namespace gui
