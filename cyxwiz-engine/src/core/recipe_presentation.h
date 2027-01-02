#pragma once

// Data Studio > Prepare > Recipe: the steps of the open graph between its Data
// Input and its model, for any type of data. A row is a node of the graph, so
// the page keeps no list of its own: what it does to a row it does to the node.
// The Row Filters come first (which files are used at all), then the steps of
// the type (Steps: image_recipe_presentation.h for pictures,
// sound_recipe_presentation.h for recordings). Pure data;
// gui/data_studio/recipe_view draws it.

#include "graph_model.h"

#include <cstddef>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace cyxwiz {
struct TrainingConfiguration;
}

namespace cyxwiz::recipe {

// When a step is done.
enum class Group {
    First,     // before the others
    Once,      // when the set is prepared, every sample of every part
    PerBatch,  // drawn again for each batch, training samples only
    Last       // with each batch, every sample
};

// On which side of a row another one can be dropped.
enum class Drop { Both, After, Before };

struct Row {
    int node_id = -1;
    std::string name;    // the node's, on the canvas
    std::string what;    // what it does, in words
    std::string output;  // what leaves it, "64 x 64 x 3"; empty: as it came
    Group group = Group::Once;
    bool can_move = false;    // it has a handle; where it may go is MoveRefusal's
    bool can_remove = false;
    Drop drop = Drop::Both;
};

// A step "+ Add" offers.
struct Addition {
    gui::NodeType type = gui::NodeType::Unknown;
    int after = -1;       // the node it goes after
    std::string label;    // empty: the node type's name
    std::string tip;      // empty: the node type's description
    std::string heading;  // the submenu it is in; empty: none
    std::string name;     // the new node's; empty: its type's
    std::map<std::string, std::string> parameters;
    std::string refusal;  // why it cannot be added now; empty: it can
    bool opens_dialog = false;  // it does nothing until the user has set it
};

// The steps of one type of data, in training's order.
class Steps {
public:
    virtual ~Steps() = default;
    // "images", "recordings".
    virtual const char* Many() const = 0;
    // Why there is no recipe to show; empty when there is.
    virtual const std::string& Reason() const = 0;
    virtual const std::vector<Row>& Rows() const = 0;
    // "spoken_digits to the model input ..."
    virtual const std::string& Subtitle() const = 0;
    // The group's heading, the line under it, and what an empty one says.
    // No heading: the group is not shown.
    struct Words {
        std::string title, note, none;
    };
    virtual Words GroupWords(Group group) const = 0;

    // Why row `from` may not move to just after row `after` (-1: first); empty
    // when it may.
    virtual std::string MoveRefusal(size_t from, long long after) const = 0;
    // The node a row placed after row `after` comes after on the canvas; -1:
    // there is none.
    virtual int NodeBefore(long long after) const = 0;
    // The output pin of `node_id` that a step after it reads; -1: its first.
    virtual int OutputOf(int /*node_id*/) const { return -1; }

    virtual std::vector<Addition> Additions(Group group) const = 0;
    // Conditions about this type's files, offered as Row Filters: the label,
    // the tip, the name and the parameters are set.
    virtual std::vector<Addition> Filters() const { return {}; }
};

// A Row Filter of the graph's.
struct Filter {
    int node_id = -1;
    std::string name, condition;
    // What the last compile says it does; `read` 0: nothing yet.
    size_t read = 0, left_out = 0;
    // The files it leaves out by name; unset: another condition.
    std::optional<std::vector<std::string>> names{};
};

// The Row Filters on the way from the Data Input `input_id` to the split, in
// order, with what `config` (may be null) says of them.
std::vector<Filter> FiltersOf(int input_id, const std::vector<gui::MLNode>& nodes, const std::vector<gui::NodeLink>& links,
                              const TrainingConfiguration* config);

// The page: the filters, then the type's steps.
class Recipe {
public:
    // `input_id`: the Data Input's node.
    Recipe(int input_id, const std::vector<Filter>& filters, std::shared_ptr<const Steps> steps);

    const Steps& Type() const { return *steps_; }
    const std::vector<Row>& Rows() const { return rows_; }
    // Of rows(), those of the graph's Row Filters: the first ones.
    size_t Filters() const { return filters_; }
    // The group the filters and "+ Add a filter" are in: the first with a heading.
    Group FilterGroup() const { return filter_group_; }

    std::string MoveRefusal(size_t from, long long after) const;
    // The order stays as it is: after itself, or after the row before it.
    bool MoveChangesNothing(size_t from, long long after) const;
    // The node to move row `from` after; -1: there is none.
    int NodeBefore(size_t from, long long after) const;
    std::vector<Addition> Additions(Group group) const;

private:
    int input_id_;
    size_t filters_;
    Group filter_group_ = Group::First;
    std::shared_ptr<const Steps> steps_;
    std::vector<Row> rows_;
};

// A step the page was sent here to propose ("Fix in Prepare"), with why.
struct Proposal {
    std::string why;                  // "100 recordings are quiet: below -35 dB."
    std::vector<Addition> additions;  // the fitting one first
    // The graph has the fitting step: its node, to show instead of adding one.
    int present = -1;
    std::string present_text;
};

}  // namespace cyxwiz::recipe
