#pragma once

// Data Studio > Prepare for an image graph (TOFIX178 1.6): the graph's image
// steps as training runs them - Resize, the steps done once when the images
// are prepared, the ones drawn per batch on training images, the batch mix,
// Normalize - each with its node, in words, with its output size. Built from
// the live compile, so the groups are training's own (SplitFixedImageTransforms:
// fixed until the first random step). Pure data; StepsOf gives the page
// (recipe_presentation.h) its rows, and gui/data_studio/picture_recipe the
// pictures.

#include "graph_compiler.h"
#include "recipe_presentation.h"

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz::image_recipe {

enum class Group { Resize, Once, PerBatch, Normalize };

struct Row {
    int node_id = -1;
    std::string name;        // the node's name on the canvas
    std::string what;        // "Center Crop 64 x 64", "Image Contrast (CLAHE) 2 / 8"
    Group group = Group::Once;
    bool opencv = false;     // an OpenCV step: done once, never after a random step
    bool random = false;     // a random device step (per batch from here on)
    bool mix = false;        // the batch mix (MixUp / CutMix): after every per-batch step, on the whole batch
    image::ImageShape output;  // after this step
    std::string output_text; // "64 x 64 x 3" (a times sign)
    // The compiled ops up to and including this row (image_augmentation.ops),
    // for a preview of the steps up to it.
    size_t ops_through = 0;
};

struct Input {
    const TrainingConfiguration* config = nullptr;  // the canvas graph's compile
    int resize_node_id = -1;                        // the graph's Resize node
    std::function<std::string(int)> name_of;        // a node's name by id
    std::string dataset;                            // "Cats_Dogs Data"
};

struct View {
    bool known = false;       // an image graph that has compiled
    std::string reason;       // why not, when not known
    std::vector<Row> rows;    // in training's order
    std::string subtitle;     // "Cats_Dogs Data to model input [64, 64, 3] · 4 steps once, 3 per batch"
    size_t once = 0, per_batch = 0;
};

View Build(const Input& in);

// The view a cut reads (TOFIX137): Build, and for a graph with no Resize its
// steps as if it had one (each picture then comes at the image's own size),
// without the Resize row. Not known when the graph has no image steps.
View StepsView(const Input& in);

// What a preview of one sample needs to show one node's work (TOFIX137): the
// graph's steps cut after the node, for PreviewImagePipeline, and which of
// that preview's pictures enter and leave the node. A picture number is 0
// for the decoded image (at the Resize size) and k for fixed[k - 1].
// Data Studio's Prepare (a picture per row) and the Plot node (before and
// after) both read it.
struct StepCut {
    bool found = false;        // the node is a row of the view
    size_t row = 0;            // its row in view.rows
    Group group = Group::Once;
    bool per_batch = false;    // drawn per batch: its pictures are the preview's draws
    bool mix = false;          // the batch mix
    image::ImageAugmentation augmentation;  // the device ops through the node (the batch mix only for the mix)
    std::vector<CvImageStep> cv_steps;      // the OpenCV steps through it
    // Done once (and Resize): the picture entering the node and the one it
    // makes. Per batch: both are the last picture done once; the draws follow.
    size_t picture_before = 0;
    size_t picture_after = 0;
};
StepCut CutAt(const View& view, const TrainingConfiguration& config, int node_id);

// True when the row's node may be dragged to another place: an image step
// with a node, not Resize, Normalize or the batch mix (training runs those
// where they are).
bool CanMove(const Row& row);

// Empty when `rows[from]` may move to just after `rows[after]` (after = -1:
// first of the steps); otherwise why not. Resize, the batch mix and
// Normalize stay where they are, and an OpenCV step may not follow a random
// one (it is done once with the images; the compiler refuses that graph).
std::string MoveRefusal(const View& view, size_t from, long long after);

// The view as the Recipe page reads it.
std::shared_ptr<const recipe::Steps> StepsOf(View view, int resize_node_id);

}  // namespace cyxwiz::image_recipe
