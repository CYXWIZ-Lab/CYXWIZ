// Data Studio > Prepare's image recipe (TOFIX178 1.6): training's image steps
// by node, in its order and groups, and which moves the compiler allows.
#include "../src/core/image_recipe_presentation.h"

#include <cstdlib>
#include <iostream>
#include <map>
#include <string>

namespace {

namespace ir = cyxwiz::image_recipe;
namespace img = cyxwiz::image;

void Check(bool condition, const std::string& message) {
    if (!condition) {
        std::cerr << "FAIL: " << message << '\n';
        std::exit(1);
    }
}

const std::string kTimes = " \xC3\x97 ";

// cnn_clahe's steps, plus a flip and a blur after it: Resize 72 exact (node 1),
// CLAHE 2 / 8 (2), Center Crop 64 (3), Horizontal Flip (4), Gaussian Blur 3,
// sigma 0.8 (5), Normalize 0.5 / 0.5 (6).
cyxwiz::TrainingConfiguration Graph() {
    cyxwiz::TrainingConfiguration c;
    c.image_preprocessing.resize_mode = cyxwiz::ResizeMode::Exact;
    c.image_preprocessing.target_width = 72;
    c.image_preprocessing.target_height = 72;
    cyxwiz::CvImageStep clahe;
    clahe.kind = cyxwiz::CvImageStepKind::Contrast;
    clahe.position = 0;
    clahe.node_id = 2;
    clahe.node_name = "Image Contrast (CLAHE)";
    c.image_cv_steps.push_back(clahe);
    img::ImageOp crop;
    crop.kind = img::ImageOpKind::CenterCrop;
    crop.height = crop.width = 64;
    img::ImageOp flip;
    flip.kind = img::ImageOpKind::HorizontalFlip;
    img::ImageOp blur;
    blur.kind = img::ImageOpKind::GaussianBlur;
    blur.kernel_size = 3;
    blur.sigma = 0.8f;
    c.image_augmentation.ops = {crop, flip, blur};
    c.image_op_node_ids = {3, 4, 5};
    c.preprocessing.has_normalization = true;
    c.preprocessing.norm_mean = 0.5f;
    c.preprocessing.norm_std = 0.5f;
    c.preprocessing.norm_node_id = 6;
    return c;
}

ir::View Build(const cyxwiz::TrainingConfiguration& c) {
    static const std::map<int, std::string> names = {{1, "Resize 64x64"}, {2, "Image Contrast (CLAHE)"},
                                                       {3, "Center Crop 64"}, {4, "Horizontal Flip"},
                                                       {5, "Blur"}, {6, "Normalize"}};
    ir::Input in;
    in.config = &c;
    in.resize_node_id = 1;
    in.dataset = "Cats_Dogs Data";
    in.name_of = [](int id) {
        const auto it = names.find(id);
        return it == names.end() ? std::string() : it->second;
    };
    return ir::Build(in);
}

void CheckRows() {
    const auto c = Graph();
    const auto v = Build(c);
    Check(v.known && v.rows.size() == 6, "six rows");
    const ir::Group groups[] = {ir::Group::Resize, ir::Group::Once,     ir::Group::Once,
                                ir::Group::PerBatch, ir::Group::PerBatch, ir::Group::Normalize};
    const int nodes[] = {1, 2, 3, 4, 5, 6};
    for (size_t i = 0; i < 6; ++i)
        Check(v.rows[i].group == groups[i] && v.rows[i].node_id == nodes[i], "row " + std::to_string(i) + ": " + v.rows[i].name);
    Check(v.rows[0].what == "Resize 72" + kTimes + "72, exact" && v.rows[0].output_text == "72" + kTimes + "72" + kTimes + "3",
          "resize: " + v.rows[0].what);
    Check(v.rows[1].opencv && !v.rows[1].random && v.rows[1].ops_through == 0, "CLAHE is an OpenCV step before the ops");
    Check(v.rows[2].output_text == "64" + kTimes + "64" + kTimes + "3" && v.rows[2].ops_through == 1, "the crop's size");
    Check(v.rows[3].random, "the flip is random");
    // A fixed step after a random one runs per batch, as training splits it.
    Check(!v.rows[4].random && v.rows[4].group == ir::Group::PerBatch, "blur after the flip: per batch");
    Check(v.rows[5].what == "mean 0.5 \xC2\xB7 std 0.5", "normalize: " + v.rows[5].what);
    {
        // From the training rows (TOFIX253 Part B): no numbers before a run measures them.
        cyxwiz::TrainingConfiguration measured = Graph();
        measured.preprocessing.norm_statistics = "training";
        measured.preprocessing.norm_per_channel = true;
        Check(Build(measured).rows[5].what == "measured on the training images when the run starts (each channel)",
              "normalize from the training rows: " + Build(measured).rows[5].what);
    }
    Check(v.once == 2 && v.per_batch == 2, "two once, two per batch");
    Check(v.subtitle == "Cats_Dogs Data to model input [64, 64, 3] \xC2\xB7 2 steps once, 2 per batch",
          "subtitle: " + v.subtitle);
}

void CheckMoves() {
    const auto c = Graph();
    const auto v = Build(c);
    Check(!ir::MoveRefusal(v, 0, 3).empty(), "Resize stays first");
    Check(!ir::MoveRefusal(v, 5, 1).empty(), "Normalize stays last");
    Check(ir::MoveRefusal(v, 4, 2).empty(), "the blur may move before the flip");
    Check(ir::MoveRefusal(v, 4, -1).empty(), "the blur may move first (it is not random)");
    const std::string clahe = ir::MoveRefusal(v, 1, 3);
    Check(clahe.find("must come before the first random step") != std::string::npos, "CLAHE after the flip: " + clahe);
    // Moving the flip first puts CLAHE after a random step.
    Check(!ir::MoveRefusal(v, 3, 0).empty(), "the flip before CLAHE is refused");
    Check(!ir::MoveRefusal(v, 2, 5).empty(), "nothing after Normalize");
    // Dropping a step after itself or after the row before it changes nothing.
    const cyxwiz::recipe::Recipe page(9, {}, ir::StepsOf(v, 1));
    Check(page.MoveChangesNothing(4, 3) && page.MoveChangesNothing(4, 4), "the blur after the flip or itself: no change");
    Check(page.MoveChangesNothing(1, 0) && page.MoveChangesNothing(1, -1), "CLAHE after the Resize: no change");
    Check(!page.MoveChangesNothing(4, 2) && !page.MoveChangesNothing(2, -1), "real moves change the order");
    // The page refuses what the steps refuse, with the same words, and says
    // nothing about a step that is dropped where it is.
    for (size_t from = 0; from < v.rows.size(); ++from)
        for (long long after = -1; after < static_cast<long long>(v.rows.size()); ++after)
            Check(page.MoveRefusal(from, after) == (after == static_cast<long long>(from) || after == static_cast<long long>(from) - 1
                                                        ? std::string() : ir::MoveRefusal(v, from, after)),
                  "the page's refusals");
}

void CheckPage() {
    // The page's rows are the steps', in the same groups.
    const auto c = Graph();
    const auto v = Build(c);
    const cyxwiz::recipe::Recipe page(9, {}, ir::StepsOf(v, 1));
    using cyxwiz::recipe::Group;
    const Group groups[] = {Group::First, Group::Once, Group::Once, Group::PerBatch, Group::PerBatch, Group::Last};
    Check(page.Rows().size() == v.rows.size() && page.Filters() == 0, "a row for every step");
    for (size_t i = 0; i < v.rows.size(); ++i)
        Check(page.Rows()[i].node_id == v.rows[i].node_id && page.Rows()[i].name == v.rows[i].name && page.Rows()[i].what == v.rows[i].what &&
                  page.Rows()[i].output == v.rows[i].output_text && page.Rows()[i].group == groups[i] &&
                  page.Rows()[i].can_move == ir::CanMove(v.rows[i]),
              "row " + std::to_string(i) + " of the page: " + page.Rows()[i].name);
    Check(page.Type().Subtitle().rfind(v.subtitle, 0) == 0, "its subtitle: " + page.Type().Subtitle());
    Check(!page.Additions(Group::Once).empty() && !page.Additions(Group::PerBatch).empty(), "steps and augmentations to add");
}

void CheckPresetAndMix() {
    auto c = Graph();
    // A preset's two ops from one node are one row; a batch mix is a per-batch row.
    img::ImageOp vflip;
    vflip.kind = img::ImageOpKind::VerticalFlip;
    c.image_augmentation.ops.push_back(vflip);
    c.image_op_node_ids.push_back(5);
    c.image_augmentation.mix = img::BatchMix::MixUp;
    c.image_augmentation.mix_alpha = 0.2f;
    c.image_mix_node_id = 7;
    const auto v = Build(c);
    Check(v.rows.size() == 7 && v.rows[4].node_id == 5 && v.rows[4].ops_through == 4 && v.rows[4].random,
          "the blur and the vertical flip share their node's row");
    Check(v.rows[5].node_id == 7 && v.rows[5].group == ir::Group::PerBatch && v.rows[5].mix &&
              v.rows[5].what.rfind("MixUp (alpha 0.2", 0) == 0,
          "the batch mix: " + v.rows[5].what);
    // Training mixes the batch after every augmentation: the mix row stays last.
    Check(!ir::CanMove(v.rows[5]) && ir::CanMove(v.rows[4]) && !ir::CanMove(v.rows[0]) && !ir::CanMove(v.rows[6]),
          "only image steps move, not the mix");
    Check(!ir::MoveRefusal(v, 5, 2).empty(), "the mix does not move");
    Check(ir::MoveRefusal(v, 3, 5).find("come before") != std::string::npos, "nothing after the mix");
    Check(ir::MoveRefusal(v, 3, 4).empty(), "a flip may still go last of the augmentations");
}

void CheckUnsizedStep() {
    // A crop larger than the resized images: the reason, not the rows.
    auto c = Graph();
    c.image_augmentation.ops[0].height = 100;
    const auto v = Build(c);
    Check(!v.known && v.rows.empty() && v.reason.find("larger") != std::string::npos, "unsized step: " + v.reason);
}

void CheckCuts() {
    // The steps before and through a node (TOFIX137), as Prepare's pictures
    // and the Plot node's before and after read them.
    auto c = Graph();
    // Image Edges (an OpenCV step) after the crop: node 8.
    cyxwiz::CvImageStep edges;
    edges.kind = cyxwiz::CvImageStepKind::Edges;
    edges.position = 1;
    edges.node_id = 8;
    edges.node_name = "Image Edges";
    c.image_cv_steps.push_back(edges);
    const auto v = Build(c);
    Check(v.known && v.rows.size() == 7 && v.rows[3].node_id == 8, "Image Edges after the crop");

    const ir::StepCut resize = ir::CutAt(v, c, 1);
    Check(resize.found && resize.group == ir::Group::Resize && resize.picture_before == 0 && resize.picture_after == 0 &&
              resize.augmentation.ops.empty() && resize.cv_steps.empty(),
          "Resize: the decoded picture, no steps");
    const ir::StepCut clahe = ir::CutAt(v, c, 2);
    Check(clahe.found && !clahe.per_batch && clahe.picture_before == 0 && clahe.picture_after == 1 &&
              clahe.cv_steps.size() == 1 && clahe.augmentation.ops.empty(),
          "CLAHE: from the decoded picture to the first done once");
    const ir::StepCut crop = ir::CutAt(v, c, 3);
    Check(crop.picture_before == 1 && crop.picture_after == 2 && crop.cv_steps.size() == 1 &&
              crop.augmentation.ops.size() == 1,
          "the crop: after CLAHE, its own op");
    const ir::StepCut cut = ir::CutAt(v, c, 8);
    Check(cut.found && cut.row == 3 && cut.group == ir::Group::Once && cut.picture_before == 2 && cut.picture_after == 3 &&
              cut.cv_steps.size() == 2 && cut.cv_steps[1].node_id == 8 && cut.augmentation.ops.size() == 1,
          "Image Edges: after the crop, both OpenCV steps and the crop");
    const ir::StepCut flip = ir::CutAt(v, c, 4);
    Check(flip.found && flip.per_batch && flip.picture_before == 3 && flip.picture_after == 3 &&
              flip.augmentation.ops.size() == 2 && flip.cv_steps.size() == 2 &&
              flip.augmentation.mix == img::BatchMix::None,
          "the flip: per batch, after everything done once");
    Check(ir::CutAt(v, c, 5).augmentation.ops.size() == 3, "the blur after the flip: three ops");
    Check(!ir::CutAt(v, c, 99).found && !ir::CutAt(v, c, -1).found, "a node not in the image path");

    // A batch mix: only its own cut keeps the mix.
    c.image_augmentation.mix = img::BatchMix::CutMix;
    c.image_mix_node_id = 7;
    const auto mixed = Build(c);
    const ir::StepCut mix = ir::CutAt(mixed, c, 7);
    Check(mix.found && mix.mix && mix.per_batch && mix.augmentation.mix == img::BatchMix::CutMix &&
              mix.augmentation.ops.size() == 3,
          "the mix: every op and the mix");
    Check(ir::CutAt(mixed, c, 4).augmentation.mix == img::BatchMix::None, "the flip leaves the mix out");

    // No Resize: the steps cut the same, at the image's own size.
    auto own = Graph();
    own.image_preprocessing.resize_mode = cyxwiz::ResizeMode::None;
    own.image_preprocessing.target_width = own.image_preprocessing.target_height = 0;
    ir::Input in;
    in.config = &own;
    in.resize_node_id = 1;
    Check(!ir::Build(in).known, "Build still asks for a Resize");
    const auto steps = ir::StepsView(in);
    Check(steps.known && steps.rows.size() == 5 && steps.rows.front().node_id == 2, "the steps without a Resize row");
    const ir::StepCut no_resize = ir::CutAt(steps, own, 3);
    Check(no_resize.found && no_resize.picture_before == 1 && no_resize.picture_after == 2, "the crop without a Resize");
    Check(!ir::CutAt(steps, own, 1).found, "no Resize row to cut at");
}

void CheckNotReady() {
    ir::Input in;
    Check(!ir::Build(in).known, "no compile yet");
    cyxwiz::TrainingConfiguration none;
    in.config = &none;
    Check(ir::Build(in).reason.find("Resize") != std::string::npos, "no Resize: says so");
}

}  // namespace

int main() {
    CheckRows();
    CheckMoves();
    CheckPage();
    CheckPresetAndMix();
    CheckUnsizedStep();
    CheckCuts();
    CheckNotReady();
    std::cout << "Image recipe presentation passed\n";
    return 0;
}
