// The node factory (TOFIX118 P2): every node type's pins and default
// parameters, moved from the editor so the Engine and headless hosts build
// identical graphs from a saved document.

#include "graph_node_factory.h"

#include "audio_manifest.h"
#include "data_parts.h"
#include "graph_compiler_dataset_hooks.h"
#include "graph_topology_utils.h"
#include "named_inputs.h"
#include "node_metadata_registry.h"
#include "extension_node_registry.h"
#include "fitted_state_link.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <iterator>
#include <tuple>
#include <unordered_set>

namespace gui {

namespace {

void PopulateStaticNodeContractFromMetadata(MLNode& node, int& next_pin_id) {
    auto& registry = cyxwiz::NodeMetadataRegistry::Instance();
    registry.Initialize();

    const auto* metadata = registry.GetMetadata(node.type);
    if (metadata == nullptr) {
        spdlog::error("No node metadata registered for type {}",
                      static_cast<int>(node.type));
        return;
    }

    cyxwiz::ApplyStaticNodeMetadataContract(*metadata, node, next_pin_id);
}

} // namespace

// The Node Browser's category (the metadata registry) - the one category
// source for the editor, colours and headless hosts (TOFIX140; the factory's
// own table missed 107 types and disagreed with the registry on 43 more).
NodeCategory GetNodeCategoryForType(NodeType type) {
    auto& registry = cyxwiz::NodeMetadataRegistry::Instance();
    registry.Initialize();
    const auto* metadata = registry.GetMetadata(type);
    return metadata ? metadata->category : NodeCategory::Unknown;
}

MLNode CreateGraphNode(NodeType type,
                       const std::string& name,
                       int& next_node_id,
                       int& next_pin_id) {
    // Preserve the established switch body while making cursor ownership
    // explicit for deterministic, GUI-free contract validation.
    int& next_node_id_ = next_node_id;
    int& next_pin_id_ = next_pin_id;

    MLNode node;
    node.id = next_node_id_++;
    node.type = type;
    node.category = GetNodeCategoryForType(type);
    node.name = name;

    // Create pins based on node type
    switch (type) {
        case NodeType::Dense: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);

            // Toolbar presets such as "Dense (128)" intentionally override
            // the metadata default; ordinary Dense creation stays schema-led.
            if (IsGeneratedDenseName(name)) {
                const size_t start = name.find('(') + 1;
                node.parameters["units"] =
                    name.substr(start, name.size() - start - 1);
            }
            break;
        }

        case NodeType::ReLU:
        case NodeType::Sigmoid:
        case NodeType::Tanh:
        case NodeType::Softmax:
        case NodeType::LeakyReLU:
        case NodeType::ELU:
        case NodeType::SELU:
        case NodeType::PReLU:
        case NodeType::GELU:
        case NodeType::Swish:
        case NodeType::Mish:
        case NodeType::Hardswish:
        case NodeType::Hardsigmoid:
        case NodeType::ReLU6: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::Output: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::Conv2D:
        case NodeType::Conv1D:
        case NodeType::Conv3D:
        case NodeType::DepthwiseConv2D: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::MaxPool2D:
        case NodeType::AvgPool2D:
        case NodeType::MaxPool1D:
        case NodeType::AvgPool1D: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::GlobalMaxPool:
        case NodeType::GlobalAvgPool:
        case NodeType::AttentivePool:
        case NodeType::AdaptiveAvgPool: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::Flatten: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::Dropout: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::BatchNorm:
        case NodeType::LayerNorm:
        case NodeType::GroupNorm:
        case NodeType::SqueezeExcitation:
        case NodeType::InstanceNorm: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Data Pipeline Nodes ==========

        case NodeType::DataLoader: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ===== Image transforms (TOFIX140): pins and settings from the registry =====
        case NodeType::Resize:
        case NodeType::CenterCrop:
        case NodeType::RandomCrop:
        case NodeType::HorizontalFlip:
        case NodeType::VerticalFlip:
        case NodeType::ImageRotate:
        case NodeType::ColorJitter:
        case NodeType::ImageGaussianBlur:
        case NodeType::Grayscale:
        case NodeType::MorphologyTransform:
        case NodeType::AdvancedAugment:
        case NodeType::AugmentationPreset:
        case NodeType::ImageContrast:
        case NodeType::ImageDenoise:
        case NodeType::ImageSharpen:
        case NodeType::ImageEdges:
        case NodeType::ImageSmooth:
        case NodeType::ImageWarp:
        case NodeType::ImagePyramid:
        case NodeType::ImageFilter:
        case NodeType::ImageGabor:
        case NodeType::RandomResizedCrop:
        case NodeType::RandomAffine:
        case NodeType::RandomPerspective:
        case NodeType::GaussianNoise:
        case NodeType::RandomGrayscale:
        case NodeType::QualityAnalyzer: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::DataSplit: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::Normalize: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::OneHotEncode: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Loss Functions ==========

        case NodeType::MSELoss:
        case NodeType::CrossEntropyLoss:
        case NodeType::FocalLoss:
        case NodeType::BCELoss:
        case NodeType::BCEWithLogits:
        case NodeType::L1Loss:
        case NodeType::SmoothL1Loss:
        case NodeType::HuberLoss:
        case NodeType::NLLLoss:
        case NodeType::SoftDiceLoss:
        case NodeType::TverskyLoss:
        case NodeType::JaccardLoss:
        case NodeType::PreferencePairLoss:
        case NodeType::CoxLoss:
        case NodeType::SISDRLoss:
        case NodeType::MultiResolutionStftLoss: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Optimizers ==========

        case NodeType::SGD:
        case NodeType::Adam:
        case NodeType::AdamW:
        case NodeType::RMSprop:
        case NodeType::Adagrad:
        case NodeType::NAdam:
        case NodeType::Adadelta:
        case NodeType::Lion:
        case NodeType::Adamax:
        case NodeType::RAdam:
        case NodeType::Adafactor:
        case NodeType::Muon:
        case NodeType::ASGD:
        case NodeType::Rprop:
        case NodeType::LARS:
        case NodeType::LAMB: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Recurrent Layers ==========

        case NodeType::LSTM:
        case NodeType::GRU: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::RNN: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::TimeDistributed: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::Embedding: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Attention & Transformer ==========

        case NodeType::MultiHeadAttention: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::CrossAttention:
        case NodeType::LinearAttention:
        case NodeType::LengthRegulator:
        case NodeType::MonotonicAlignment:
        case NodeType::DurationAverage:
        case NodeType::ApplyMask:
        case NodeType::CosineDense:
        case NodeType::PairedEmbeddings: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::TransformerEncoder:
        case NodeType::CyxTransformerDecoder:
        case NodeType::TransformerDecoder:
        case NodeType::PositionalEncoding: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Shape Operations ==========

        case NodeType::Reshape:
        case NodeType::View:
        case NodeType::Permute:
        case NodeType::Squeeze:
        case NodeType::Unsqueeze:
        case NodeType::TensorBroadcastTo:
        case NodeType::TensorExpand:
        case NodeType::TensorIndexSelect: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::Split: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Merge Operations ==========

        case NodeType::Concatenate:
        case NodeType::Add:
        case NodeType::Multiply:
        case NodeType::Average: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Tensor Reductions ==========

        case NodeType::TensorSum:
        case NodeType::TensorMean:
        case NodeType::TensorMax:
        case NodeType::TensorMin:
        case NodeType::TensorProd:
        case NodeType::TensorVar:
        case NodeType::TensorStd: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::TensorPow:
        case NodeType::TensorSqrt:
        case NodeType::TensorExp:
        case NodeType::TensorLog:
        case NodeType::TensorAbs:
        case NodeType::TensorSign:
        case NodeType::TensorClip: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::TensorDot:
        case NodeType::TensorBatchMatMul:
        case NodeType::TensorCompare:
        case NodeType::TensorLogicalMask: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Learning Rate Schedulers ==========

        case NodeType::StepLR:
        case NodeType::CosineAnnealing:
        case NodeType::ReduceOnPlateau:
        case NodeType::ExponentialLR:
        case NodeType::WarmupScheduler: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Regularization ==========

        case NodeType::L1Regularization:
        case NodeType::L2Regularization:
        case NodeType::ElasticNet: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Utility Nodes ==========

        case NodeType::Lambda:
        case NodeType::Identity:
        case NodeType::Parameter:
        case NodeType::Constant:
        case NodeType::SignalSlider:
        case NodeType::SineWave:
        case NodeType::StepSignal:
        case NodeType::RampSignal:
        case NodeType::SignalScope: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ===== DNN Inference Nodes =====
        case NodeType::DNNModelLoad: {
            NodePin model_out;
            model_out.id = next_pin_id_++;
            model_out.type = PinType::Parameters;
            model_out.name = "Model";
            model_out.is_input = false;
            node.outputs.push_back(model_out);
            node.parameters["model_path"] = "";
            node.parameters["config_path"] = "";
            node.parameters["model_type"] = "yolov4";
            node.parameters["backend"] = "cuda";
            break;
        }

        case NodeType::DNNDetect: {
            NodePin image_in;
            image_in.id = next_pin_id_++;
            image_in.type = PinType::Tensor;
            image_in.name = "Image";
            image_in.is_input = true;
            node.inputs.push_back(image_in);
            NodePin model_in;
            model_in.id = next_pin_id_++;
            model_in.type = PinType::Parameters;
            model_in.name = "Model";
            model_in.is_input = true;
            node.inputs.push_back(model_in);
            NodePin boxes_out;
            boxes_out.id = next_pin_id_++;
            boxes_out.type = PinType::Tensor;
            boxes_out.name = "Detections";
            boxes_out.is_input = false;
            node.outputs.push_back(boxes_out);
            node.parameters["confidence"] = "0.5";
            node.parameters["nms_threshold"] = "0.4";
            break;
        }

        case NodeType::DNNClassify:
        case NodeType::DNNPoseEstimate:
        case NodeType::DNNFaceDetect:
        case NodeType::DNNPreprocess: {
            NodePin image_in;
            image_in.id = next_pin_id_++;
            image_in.type = PinType::Tensor;
            image_in.name = "Image";
            image_in.is_input = true;
            node.inputs.push_back(image_in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Tensor;
            out.name = "Output";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["threshold"] = "0.5";
            break;
        }

        case NodeType::PretrainedYOLO:
        case NodeType::PretrainedMobileNet:
        case NodeType::PretrainedOpenPose:
        case NodeType::PretrainedFaceNet: {
            NodePin image_in;
            image_in.id = next_pin_id_++;
            image_in.type = PinType::Tensor;
            image_in.name = "Image";
            image_in.is_input = true;
            node.inputs.push_back(image_in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Tensor;
            out.name = "Output";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["confidence"] = "0.5";
            node.parameters["backend"] = "cuda";
            break;
        }

        case NodeType::NonMaxSuppression:
        case NodeType::ArgMax:
        case NodeType::TopK:
        case NodeType::ThresholdFilter: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Tensor;
            in.name = "Input";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Tensor;
            out.name = "Output";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["threshold"] = "0.5";
            break;
        }

        // ========== Text Processing Nodes ==========

        case NodeType::TextTokenizer: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::TextVocabulary: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Tensor;
            in.name = "Text Data";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Tensor;
            out.name = "Vocabulary";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["source_csv"] = "";
            node.parameters["text_col"] = "text";
            node.parameters["tokenizer_type"] = "1";
            node.parameters["method"] = "word";
            node.parameters["lowercase"] = "true";
            node.parameters["min_freq"] = "1";
            node.parameters["min_word_freq"] = "1";
            node.parameters["max_vocab_size"] = "-1";
            node.parameters["vocab_file"] = "";
            break;
        }

        case NodeType::TextPadding: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Tensor;
            in.name = "Sequences";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Tensor;
            out.name = "Padded";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["max_length"] = "512";
            node.parameters["pad_value"] = "0";
            break;
        }

        case NodeType::NERSequenceBuilder: {
            NodePin data_in;
            data_in.id = next_pin_id_++;
            data_in.type = PinType::Dataset;
            data_in.name = "Rows";
            data_in.is_input = true;
            node.inputs.push_back(data_in);
            NodePin sequences_out;
            sequences_out.id = next_pin_id_++;
            sequences_out.type = PinType::Tensor;
            sequences_out.name = "Sequence Samples";
            sequences_out.is_input = false;
            node.outputs.push_back(sequences_out);
            node.parameters["token_column"] = "tokens";
            node.parameters["pos_column"] = "";
            node.parameters["tag_column"] = "ner_tags";
            node.parameters["sentence_id_column"] = "";
            node.parameters["max_sequence_length"] = "0";
            node.parameters["ignore_index"] = "-100";
            break;
        }

        case NodeType::TokenVocabulary: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Tokens";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Parameters;
            out.name = "Token Vocabulary";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["min_freq"] = "1";
            node.parameters["max_vocab_size"] = "0";
            node.parameters["lowercase"] = "true";
            node.parameters["pad_token"] = "[PAD]";
            node.parameters["unk_token"] = "[UNK]";
            break;
        }

        case NodeType::POSVocabulary: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "POS Tags";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Parameters;
            out.name = "POS Vocabulary";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["min_freq"] = "1";
            node.parameters["max_vocab_size"] = "0";
            node.parameters["lowercase"] = "false";
            node.parameters["pad_token"] = "[PAD]";
            node.parameters["unk_token"] = "[UNK]";
            break;
        }

        case NodeType::NERTagVocabulary: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "NER Tags";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Parameters;
            out.name = "NER Tag Vocabulary";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["outside_tag"] = "O";
            node.parameters["bio_scheme"] = "BIO";
            break;
        }

        case NodeType::SequenceTagOutput: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Tensor;
            in.name = "Token Logits";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Tensor;
            out.name = "Predictions";
            out.is_input = false;
            out.is_required = false;
            node.outputs.push_back(out);
            node.parameters["num_tags"] = "0";
            node.parameters["tag_vocab_file"] = "";
            node.parameters["decode_scheme"] = "BIO";
            break;
        }

        case NodeType::PairDatasetBuilder:
        case NodeType::TripletDatasetBuilder:
        case NodeType::ContrastiveLoss:
        case NodeType::CosineEmbeddingLoss:
        case NodeType::TripletLoss:
        case NodeType::AngularMarginLoss:
        case NodeType::MatchingPairsLoss:
        case NodeType::PairMetrics:
        case NodeType::RetrievalMetrics:
        case NodeType::EmbeddingOutput:
        case NodeType::PairScoreOutput: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Upsampling Layers ==========

        case NodeType::ConvTranspose2D:
        case NodeType::Upsample:
        case NodeType::PixelShuffle: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Time-Series Nodes ==========

        case NodeType::RowCountCheck: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Data";
            in.is_input = true;
            in.description = "Table to check.";
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Dataset;
            out.name = "Data";
            out.is_input = false;
            out.description = "The same table, passed through when the check holds.";
            node.outputs.push_back(out);
            node.parameters["check_name"] = "";
            node.parameters["check"] = "row_count";
            node.parameters["expected_rows"] = "";
            node.parameters["min_rows"] = "";
            node.parameters["max_rows"] = "";
            node.parameters["count_true_column"] = "";
            node.parameters["count_column"] = "";
            node.parameters["count_value"] = "";
            node.parameters["column"] = "";
            node.parameters["columns"] = "";
            node.parameters["allowed"] = "";
            node.parameters["min_value"] = "";
            node.parameters["max_value"] = "";
            node.parameters["on_failure"] = "stop";
            break;
        }

        case NodeType::TimeSeriesSegment: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Data";
            in.is_input = true;
            in.description =
                "Time-ordered table containing a timestamp column.";
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Dataset;
            out.name = "Segmented";
            out.is_input = false;
            out.description =
                "Original table plus continuous segment and time-delta "
                "metadata. Duplicate, backward, null, or unparseable "
                "timestamps fail closed.";
            node.outputs.push_back(out);
            node.parameters["timestamp_col"] = "";
            node.parameters["gap_threshold_seconds"] = "30";
            node.parameters["segment_col"] = "__segment_id";
            node.parameters["delta_col"] = "__time_delta_seconds";
            break;
        }

        case NodeType::TimeSeriesWindow: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Data";
            in.is_input = true;
            in.description =
                "Time-ordered tabular stream from DataInput or "
                "TimeSeriesFeatures. Must contain value_col plus any "
                "feature_cols you want windowed.";
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Dataset;
            out.name = "Windowed";
            out.is_input = false;
            out.description =
                "Windowed Arrow table with x_* feature columns and a "
                "y label column plus ordered y_1.. targets when "
                "label_width > 1. Hidden target-bound metadata supports "
                "leakage-safe chronological splitting. Optional "
                "__window_start_time metadata is emitted when time_col is set.";
            node.outputs.push_back(out);
            // Phase 4 canonical params read by TimeSeriesWindowOperator.
            // value_col is required and has no reasonable default; the
            // user must fill it in via Properties before training. Leaving
            // it empty here trips the operator's Configure error which
            // the compile gate surfaces before training launch.
            // feature_cols is optional multivariate extension: comma-sep
            // names of extra columns to window alongside value_col.
            // Typically populated by upstream TimeSeriesFeatures lag /
            // rolling columns.
            node.parameters["value_col"] = "";
            node.parameters["feature_cols"] = "";
            // Optional numeric time column (unix epoch / day index).
            // When set, TimeSeriesWindow emits a __window_start_time
            // metadata column for forecast-plotting alignment. __-prefix
            // hides it from feature auto-detect. Empty = off.
            node.parameters["time_col"] = "";
            node.parameters["segment_col"] = "";
            node.parameters["input_width"] = "12";
            node.parameters["label_width"] = "1";
            node.parameters["shift"] = "1";
            break;
        }

        case NodeType::TimeSeriesFeatures: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Data";
            in.is_input = true;
            in.description =
                "Time-ordered tabular stream containing value_col. "
                "Augments the table with lag and rolling-aggregation "
                "columns derived from value_col.";
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Dataset;
            out.name = "Enriched";
            out.is_input = false;
            out.description =
                "Same rows as Data plus lag_<n> and rolling_<agg>_<w> "
                "columns. Feed into TimeSeriesWindow so feature_cols "
                "can pick up the new columns alongside value_col.";
            node.outputs.push_back(out);
            // Phase 4 canonical params read by TimeSeriesFeaturesOperator.
            // value_col is required and has no default; user must fill
            // via Properties before training. Operator's Configure errors
            // if empty; compile gate surfaces it.
            node.parameters["value_col"] = "";
            node.parameters["lag_values"] = "";      // e.g. "1,12"
            node.parameters["rolling_windows"] = ""; // e.g. "7"
            // Rolling aggregations (csv of mean/std/min/max/median).
            // Empty defaults to "mean" so existing graphs don't change
            // their column schema.
            node.parameters["rolling_aggregations"] = "mean";
            break;
        }

        case NodeType::TimeSeriesSplit: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Data";
            in.is_input = true;
            in.description =
                "Time-ordered tabular stream. Unlike DataSplit, rows "
                "are not shuffled; the split is chronological so the "
                "model never sees future data during training.";
            node.inputs.push_back(in);
            NodePin partitioned_out;
            partitioned_out.id = next_pin_id_++;
            partitioned_out.type = PinType::Dataset;
            partitioned_out.name = "Partitioned";
            partitioned_out.is_input = false;
            partitioned_out.description =
                "Input table with an appended __partition__ column: "
                "0=train, 1=validation, 2=test.";
            node.outputs.push_back(partitioned_out);
            // Chronological 80/10/10 split. The operator validates that
            // ratios sum to 1.0 +/- 0.01.
            node.parameters["train_ratio"] = "0.8";
            node.parameters["val_ratio"] = "0.1";
            node.parameters["test_ratio"] = "0.1";
            node.parameters["boundary_policy"] = "targets_within_partition";
            // Optional exact source-row cutoffs. -1 uses ratios against the
            // original source timeline reconstructed from window metadata.
            node.parameters["train_end_source_row"] = "-1";
            node.parameters["val_end_source_row"] = "-1";
            break;
        }

        case NodeType::LogTransform: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Data";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Dataset;
            out.name = "Transformed";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["columns"] = "";
            node.parameters["label_col"] = "";
            node.parameters["exclude_columns"] = "";
            node.parameters["base"] = "natural";
            node.parameters["use_log1p"] = "true";
            break;
        }

        case NodeType::Differencing: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Data";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Dataset;
            out.name = "Differenced";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["value_col"] = "";
            node.parameters["lag"] = "1";
            node.parameters["order"] = "1";
            break;
        }

        // Time series analysis (TOFIX129 D6): the parameters the operators
        // in time_series_analysis_operators read.
        case NodeType::TimeSeriesDecomposition: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Data";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Dataset;
            out.name = "Decomposed";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["signal_col"] = "";
            node.parameters["period"] = "-1";          // -1 finds it
            node.parameters["algorithm"] = "stl";      // stl / classical
            node.parameters["method"] = "additive";    // classical: additive / multiplicative
            node.parameters["seasonal_window"] = "7";
            node.parameters["robust"] = "false";
            break;
        }

        case NodeType::ACFNode: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Data";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Dataset;
            out.name = "ACF";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["signal_col"] = "";
            node.parameters["max_lag"] = "-1";
            node.parameters["confidence"] = "0.95";
            break;
        }

        case NodeType::PACFNode: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Data";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Dataset;
            out.name = "PACF";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["signal_col"] = "";
            node.parameters["max_lag"] = "-1";
            node.parameters["confidence"] = "0.95";
            break;
        }

        case NodeType::StationarityTest: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Data";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Dataset;
            out.name = "Results";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["signal_col"] = "";
            node.parameters["regression"] = "c";       // c / ct
            node.parameters["max_lags"] = "-1";
            break;
        }

        case NodeType::SeasonalityDetector: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Data";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Dataset;
            out.name = "Periods";
            out.is_input = false;
            node.outputs.push_back(out);
            node.parameters["signal_col"] = "";
            node.parameters["min_period"] = "2";
            node.parameters["max_period"] = "-1";
            break;
        }

        case NodeType::ARIMAForecaster: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Data";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Dataset;
            out.name = "Forecast";
            out.is_input = false;
            node.outputs.push_back(out);
            // p / d / q = -1 are chosen; horizon rows are added with forecast / low / high.
            node.parameters["signal_col"] = "";
            node.parameters["time_col"] = "";
            node.parameters["p"] = "-1";
            node.parameters["d"] = "-1";
            node.parameters["q"] = "-1";
            node.parameters["horizon"] = "12";
            node.parameters["level"] = "0.95";
            break;
        }

        case NodeType::ExponentialSmoothing: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Data";
            in.is_input = true;
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Dataset;
            out.name = "Forecast";
            out.is_input = false;
            node.outputs.push_back(out);
            // alpha / beta / gamma = -1 are estimated; period -1 is found; horizon rows are added.
            node.parameters["signal_col"] = "";
            node.parameters["time_col"] = "";
            node.parameters["method"] = "holt_winters";  // simple / holt / holt_winters
            node.parameters["seasonal"] = "additive";    // additive / multiplicative
            node.parameters["period"] = "-1";
            node.parameters["damped"] = "false";
            node.parameters["alpha"] = "-1";
            node.parameters["beta"] = "-1";
            node.parameters["gamma"] = "-1";
            node.parameters["horizon"] = "12";
            node.parameters["level"] = "0.95";
            break;
        }

        // ========== Audio Processing Nodes ==========

        case NodeType::Spectrogram:
        case NodeType::MelSpectrogram:
        case NodeType::MelToAudio:
        case NodeType::Pitch:
        case NodeType::KaldiFilterbank:
        case NodeType::Chroma:
        case NodeType::VoiceActivity:
        case NodeType::EvenLevel:
        case NodeType::MFCC: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::AudioAugmentation: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Reinforcement Learning Nodes (TOFIX195 S4.3) ==========

        case NodeType::RLEnvironment:
        case NodeType::PolicyHead:
        case NodeType::ValueHead:
        case NodeType::PPO:
        case NodeType::QHead:  // TOFIX216
        case NodeType::SAC:
        case NodeType::TD3:
        case NodeType::DQN:
        case NodeType::TaskObservations:  // TOFIX257 part B
        case NodeType::TaskRewards:
        case NodeType::TaskEnds:
        case NodeType::TaskStart:
        case NodeType::TaskActions: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::PluginCustom: {
            // `name` is the extension type id. A copy of the descriptor: the
            // provider may unload while the node lives on.
            const auto descriptor = cyxwiz::ExtensionNodeRegistry::Instance().Find(name);
            node.extension_type_id = name;
            if (descriptor.has_value()) {
                node.name = descriptor->metadata.name;
                node.extension_version = descriptor->version;
                node.extension_content_hash = descriptor->content_hash;
                const auto append_pins = [&](const std::vector<cyxwiz::PortDefinition>& ports,
                                             bool is_input, std::vector<NodePin>& pins) {
                    for (const auto& port : ports) {
                        NodePin p;
                        p.id = next_pin_id_++;
                        p.type = port.type;
                        p.name = port.name;
                        p.is_input = is_input;
                        p.description = port.description;
                        pins.push_back(p);
                    }
                };
                append_pins(descriptor->metadata.inputs, true, node.inputs);
                append_pins(descriptor->metadata.outputs, false, node.outputs);
                for (const auto& parameter : descriptor->metadata.parameters) {
                    node.parameters[parameter.name] = parameter.default_value;
                }
                // Dynamic pin support
                if (descriptor->supports_dynamic_pins) {
                    node.has_dynamic_pins = true;
                    node.dynamic_pin_trigger = descriptor->dynamic_pin_trigger;
                }
            } else {
                // The extension is not registered: keep the identity and
                // give the node one input and one output.
                node.extension_missing = true;
                std::string provider_id;
                std::string type_name;
                node.name = cyxwiz::SplitExtensionTypeId(name, provider_id, type_name)
                    ? type_name + " (not installed)"
                    : "Extension node (not installed)";
                NodePin in; in.id = next_pin_id_++; in.type = PinType::Tensor;
                in.name = "Input"; in.is_input = true; node.inputs.push_back(in);
                NodePin out; out.id = next_pin_id_++; out.type = PinType::Tensor;
                out.name = "Output"; out.is_input = false; node.outputs.push_back(out);
            }
            break;
        }

        // ========== Smart I/O Nodes (Universal Data Input/Output) ==========

        case NodeType::DataInput: {
            // The dialog owns dynamic source, parser, schema, and loading
            // fields. Metadata owns only the new node's static contract.
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::DataOutput: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::SeasonalNaive: {
            NodePin in;
            in.id = next_pin_id_++;
            in.type = PinType::Dataset;
            in.name = "Windowed";
            in.is_input = true;
            in.description =
                "Canonical Sliding Window table containing x_* history and "
                "ordered y targets. Time-series split metadata is optional.";
            node.inputs.push_back(in);
            NodePin out;
            out.id = next_pin_id_++;
            out.type = PinType::Dataset;
            out.name = "Predictions";
            out.is_input = false;
            out.description =
                "Long-form actual and seasonal-naive prediction rows. "
                "Filter __partition__ = 2 for held-out testing, then connect "
                "to Regression Metrics.";
            node.outputs.push_back(out);
            node.parameters["seasonal_period"] = "1";
            break;
        }

        case NodeType::DataConvert: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== Legacy Data Source Nodes (kept for compatibility) ==========

        case NodeType::CSVFile: {
            // CSV File data source node - loads CSV into dataset
            NodePin output_pin;
            output_pin.id = next_pin_id_++;
            output_pin.type = PinType::Dataset;
            output_pin.name = "Data";
            output_pin.is_input = false;
            node.outputs.push_back(output_pin);

            node.parameters["file_path"] = "";
            node.parameters["delimiter"] = ",";
            node.parameters["header"] = "true";
            break;
        }

        case NodeType::FilterRows:
        case NodeType::SelectColumns: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::DescribeStats: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::JoinTables: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::SortRows:
        case NodeType::GroupByAggregate:
        case NodeType::FillMissingValues:
        case NodeType::RemoveDuplicateRows:
        case NodeType::RenameColumns: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::SampleRows:
        case NodeType::ValueCounts:
        case NodeType::CorrelationMatrix: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::SQLQuery: {
            // SQL step (contract 1): input table -> read-only SELECT -> result.
            // The output stays pin 0, so older source-shaped graphs keep their
            // links; without sql_contract_version they are rejected at run.
            // Schema-led so every declared parameter (incl. input_aliases for
            // multi-input steps) is seeded with its metadata default.
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::ParquetFile: {
            // Parquet File data source node
            NodePin output_pin;
            output_pin.id = next_pin_id_++;
            output_pin.type = PinType::Dataset;
            output_pin.name = "Data";
            output_pin.is_input = false;
            node.outputs.push_back(output_pin);

            node.parameters["file_path"] = "";
            break;
        }

        case NodeType::ExportCSV:
        case NodeType::ExportParquet:
        case NodeType::ExportJSON:
        case NodeType::ExportExcel: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ========== KNIME-Style Table Manipulation Nodes ==========

        case NodeType::TableSplitter: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::CellExtractor: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::CellUpdater: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::RowAppender: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::ColumnAppender: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::RowToColumnNames:
        case NodeType::TableCropper:
        case NodeType::Unpivot:
        case NodeType::StringManipulation:
        case NodeType::MathFormula:
        case NodeType::RuleEngine: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        
        // ===== Phase 4: Machine Learning Algorithm Nodes =====

        // Clustering nodes
        case NodeType::KMeansCluster:
        case NodeType::DBSCANCluster:
        case NodeType::HierarchicalCluster:
        case NodeType::GMMCluster: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // Dimensionality Reduction nodes
        case NodeType::PCANode: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::TSNENode:
        case NodeType::UMAPNode: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // Classification nodes
        case NodeType::DecisionTreeClassifier:
        case NodeType::RandomForestClassifier:
        case NodeType::GradientBoostingClassifier:
        case NodeType::TreeModelPredictor: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::RegressionModelPredictor:
        case NodeType::ClassicModelPredictor: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // Classic ML classifiers (TOFIX145 Group C): Data in, Predictions and
        // Model out, from their metadata.
        case NodeType::SVMClassifier:
        case NodeType::KNNClassifier:
        case NodeType::NaiveBayesClassifier:
        case NodeType::LogisticRegressionNode: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // Regression nodes
        case NodeType::LinearRegressionNode:
        case NodeType::PolynomialRegressionNode:
        case NodeType::SVMRegressor:
        case NodeType::CoxModel: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // A blend of several prediction columns (TOFIX274 274.4a).
        case NodeType::CombinePredictions: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ===== Phase 4: Model Evaluation Nodes =====
        case NodeType::ConfusionMatrixNode:
        case NodeType::ROCCurveNode:
        case NodeType::PRCurveNode: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::FeatureImportanceNode: {
            NodePin model_in;
            model_in.id = next_pin_id_++;
            model_in.type = PinType::Parameters;
            model_in.name = "Model";
            model_in.is_input = true;
            node.inputs.push_back(model_in);

            NodePin importance_out;
            importance_out.id = next_pin_id_++;
            importance_out.type = PinType::Dataset;
            importance_out.name = "Importance";
            importance_out.is_input = false;
            node.outputs.push_back(importance_out);

            node.parameters["method"] = "builtin";
            break;
        }

        case NodeType::RegressionMetricsNode:
        case NodeType::HypothesisTest:
        case NodeType::CrossValidationNode:
        case NodeType::LearningCurvesNode:
        case NodeType::ClassificationMetricsNode:
        case NodeType::TestEvaluationNode: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ===== Phase 4: Data Preprocessing Nodes =====
        case NodeType::StandardScaler: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::MinMaxScaler:
        case NodeType::RobustScaler:
        case NodeType::MaxAbsScaler:
        case NodeType::QuantileTransform:
        case NodeType::PowerTransform:
        case NodeType::LabelEncoder:
        case NodeType::OrdinalEncoder:
        case NodeType::TargetEncoder: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // (TrainTestSplit case removed — use NodeType::DataSplit instead,
        //  which supports 3-way train/val/test split and is the single source
        //  of truth for dataset partitioning.)

        // ===== Phase 8: Advanced Preprocessing Nodes (UI Consolidation) =====
        case NodeType::OutlierDetector: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }


        case NodeType::DataValidator: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ===== Phase 4: Dataset Source Nodes (UI Consolidation) =====
        case NodeType::ImageFolderDataset: {
            // ImageFolderDataset - Load images from folder with class labels
            NodePin images_out;
            images_out.id = next_pin_id_++;
            images_out.type = PinType::Dataset;
            images_out.name = "Images";
            images_out.is_input = false;
            node.outputs.push_back(images_out);

            NodePin labels_out;
            labels_out.id = next_pin_id_++;
            labels_out.type = PinType::Tensor;
            labels_out.name = "Labels";
            labels_out.is_input = false;
            node.outputs.push_back(labels_out);

            NodePin metadata_out;
            metadata_out.id = next_pin_id_++;
            metadata_out.type = PinType::Dataset;
            metadata_out.name = "Metadata";
            metadata_out.is_input = false;
            node.outputs.push_back(metadata_out);

            node.parameters["path"] = "";                      // Folder path
            node.parameters["extensions"] = ".jpg,.png,.bmp";  // File extensions to include
            node.parameters["class_mode"] = "folder";          // folder, filename, none
            node.parameters["recursive"] = "true";             // Scan subdirectories
            break;
        }

        case NodeType::MNISTDataset: {
            // MNISTDataset - Load MNIST handwritten digits
            NodePin images_out;
            images_out.id = next_pin_id_++;
            images_out.type = PinType::Tensor;
            images_out.name = "Images";
            images_out.is_input = false;
            node.outputs.push_back(images_out);

            NodePin labels_out;
            labels_out.id = next_pin_id_++;
            labels_out.type = PinType::Tensor;
            labels_out.name = "Labels";
            labels_out.is_input = false;
            node.outputs.push_back(labels_out);

            node.parameters["split"] = "train";                // train, test
            node.parameters["path"] = "";                      // Cache directory (default: ~/.cyxwiz/datasets)
            node.parameters["download"] = "true";              // Auto-download if missing
            node.parameters["flatten"] = "false";              // Flatten 28x28 to 784
            break;
        }

        case NodeType::CIFAR10Dataset: {
            // CIFAR10Dataset - Load CIFAR-10 image classification dataset
            NodePin images_out;
            images_out.id = next_pin_id_++;
            images_out.type = PinType::Tensor;
            images_out.name = "Images";
            images_out.is_input = false;
            node.outputs.push_back(images_out);

            NodePin labels_out;
            labels_out.id = next_pin_id_++;
            labels_out.type = PinType::Tensor;
            labels_out.name = "Labels";
            labels_out.is_input = false;
            node.outputs.push_back(labels_out);

            node.parameters["split"] = "train";                // train, test
            node.parameters["path"] = "";                      // Cache directory (default: ~/.cyxwiz/datasets)
            node.parameters["download"] = "true";              // Auto-download if missing
            break;
        }

        case NodeType::KaggleDataset: {
            // KaggleDataset - Load dataset from Kaggle
            NodePin dataset_out;
            dataset_out.id = next_pin_id_++;
            dataset_out.type = PinType::Dataset;
            dataset_out.name = "Dataset";
            dataset_out.is_input = false;
            node.outputs.push_back(dataset_out);

            node.parameters["dataset_id"] = "";                // Kaggle dataset ID (e.g., "username/dataset-name")
            node.parameters["path"] = "";                      // Download path
            node.parameters["unzip"] = "true";                 // Auto-unzip downloaded files
            break;
        }

        // ===== Phase 6: Advanced Augmentation Nodes (UI Consolidation) =====
        // ===== Phase 4: Signal Processing Nodes =====
        case NodeType::FFTNode:
        case NodeType::FilterDesigner:
        case NodeType::Convolution1D: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::IFFTNode:
        case NodeType::WaveletTransform: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        // ===== Phase 4: Text Analytics Nodes =====
        case NodeType::TFIDFVectorizer:
        case NodeType::CountVectorizer:
        case NodeType::SentimentAnalyzer: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::WordEmbeddings: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::NamedEntityRecognizer: {
            NodePin input_pin;
            input_pin.id = next_pin_id_++;
            input_pin.type = PinType::Dataset;
            input_pin.name = "Text";
            input_pin.is_input = true;
            node.inputs.push_back(input_pin);

            NodePin output_pin;
            output_pin.id = next_pin_id_++;
            output_pin.type = PinType::Dataset;
            output_pin.name = "Entities";
            output_pin.is_input = false;
            node.outputs.push_back(output_pin);

            node.parameters["model"] = "spacy";
            break;
        }

        // ===== Phase 4: Utility Nodes =====
        case NodeType::CalculatorNode:
        case NodeType::UnitConverter:
        case NodeType::RegexTester:
        case NodeType::JSONPathExtractor:
        case NodeType::DataProfiler: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        case NodeType::Plot:
        case NodeType::Dashboard: {
            PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
            break;
        }

        default: {
            auto& registry = cyxwiz::NodeMetadataRegistry::Instance();
            registry.Initialize();
            if (registry.GetMetadata(type) != nullptr) {
                // Registered built-ins use the central contract even before a
                // specialized creation case is added. Unknown/dynamic plugin
                // nodes retain the compatibility Tensor fallback below.
                PopulateStaticNodeContractFromMetadata(node, next_pin_id_);
                break;
            }

            NodePin input_pin{};
            input_pin.id = next_pin_id_++;
            input_pin.type = PinType::Tensor;
            input_pin.name = "Input";
            input_pin.is_input = true;
            node.inputs.push_back(input_pin);

            NodePin output_pin{};
            output_pin.id = next_pin_id_++;
            output_pin.type = PinType::Tensor;
            output_pin.name = "Output";
            output_pin.is_input = false;
            node.outputs.push_back(output_pin);
            break;
        }
    }

    return node;
}

MLNode CreateExtensionGraphNode(const std::string& type_id, int& next_node_id, int& next_pin_id) {
    return CreateGraphNode(NodeType::PluginCustom, type_id, next_node_id, next_pin_id);
}

namespace {

// What a saved pin gives, for its hover.
std::string PinDescription(const cyxwiz::DataPin& pin) {
    const auto type = cyxwiz::TypesOfData::Instance().Find(pin.type);
    std::string text = type ? type->word : "The type '" + pin.type + "', whose plugin is not there";
    using From = cyxwiz::DataPin::From;
    if (pin.from == From::Label) text += " from the label column chosen on the Data Input";
    else if (pin.from == From::Together) text += ": every column of this type that no other pin reads";
    else if (pin.columns.empty()) text += ": no column chosen yet";
    else {
        text += pin.columns.size() == 1 ? " from the column " : " from the columns ";
        for (size_t i = 0; i < pin.columns.size(); ++i) text += (i ? ", '" : "'") + pin.columns[i] + "'";
    }
    if (!type) return text;
    text += "; [rows";
    for (const std::string& axis : type->axes) text += ", " + axis;
    text += "]";
    if (type->join == cyxwiz::TypeOfData::Join::Fill) text += ", with each row's own length";
    return text;
}

// The list a Data Loader saved, as far as it can be read; empty when it has none.
std::vector<cyxwiz::DataPin> SavedPins(const MLNode& node) {
    return HasSavedPins(node) ? cyxwiz::ReadablePins(node.parameters.at(cyxwiz::kPinsParameter)) : std::vector<cyxwiz::DataPin>();
}

std::vector<NodePin> OutputsOf(const std::vector<cyxwiz::DataPin>& pins) {
    std::vector<NodePin> outputs;
    outputs.reserve(pins.size());
    for (const cyxwiz::DataPin& pin : pins) {
        NodePin output;
        output.type = pin.from == cyxwiz::DataPin::From::Label ? PinType::Labels : PinType::Tensor;
        output.name = pin.name;
        output.is_input = false;
        output.is_required = false;
        output.description = PinDescription(pin);
        outputs.push_back(std::move(output));
    }
    return outputs;
}

// The outputs a dataset.v2 Data Loader's parameters say, without ids.
std::vector<NodePin> DataLoaderOutputs(const MLNode& node) {
    std::vector<NodePin> outputs = OutputsOf(SavedPins(node));
    if (!outputs.empty()) return outputs;
    for (const auto& [type, name, required, description] :
         {std::tuple{PinType::Tensor, cyxwiz::kDataPin, true, "Batched feature tensor for the model."},
          std::tuple{PinType::Labels, cyxwiz::kLabelsPin, false, "Batched labels for supervised loss targets."}}) {
        NodePin pin;
        pin.type = type;
        pin.name = name;
        pin.is_input = false;
        pin.is_required = required;
        pin.description = description;
        outputs.push_back(std::move(pin));
    }
    return outputs;
}

// A pin a sync or a change took off its node, and why.
struct GonePin {
    int node_id;
    RemovedPin pin;
    std::string reason;
};

// Removes the links on the pins of `gone`, and names each.
std::vector<std::string> RemoveLinksOn(const std::vector<GonePin>& gone, const std::vector<MLNode>& nodes,
                                       std::vector<NodeLink>& links) {
    std::vector<std::string> removed_links;
    const auto node_named = [&nodes](int id) -> const MLNode* {
        for (const auto& node : nodes)
            if (node.id == id) return &node;
        return nullptr;
    };
    // One side of a link: "'Node' pin", the pin's name read from the node
    // (or from the removed pin, no longer on it).
    const auto side = [&](int node_id, int pin_id, bool input, const GonePin* removed) {
        const MLNode* node = node_named(node_id);
        std::string text = "'" + (node ? node->name : std::to_string(node_id)) + "'";
        if (removed) return text + " " + removed->pin.name;
        if (node)
            for (const auto& pin : input ? node->inputs : node->outputs)
                if (pin.id == pin_id) return text + " " + pin.name;
        return text;
    };
    std::erase_if(links, [&](const NodeLink& link) {
        for (const GonePin& g : gone) {
            const bool on_pin = g.pin.is_input ? link.to_node == g.node_id && link.to_pin == g.pin.id
                                               : link.from_node == g.node_id && link.from_pin == g.pin.id;
            if (!on_pin) continue;
            removed_links.push_back(
                "Removed the link " + side(link.from_node, link.from_pin, false, g.pin.is_input ? nullptr : &g) +
                " -> " + side(link.to_node, link.to_pin, true, g.pin.is_input ? &g : nullptr) + " (link #" +
                std::to_string(link.id) + "): " + g.reason);
            return true;
        }
        return false;
    });
    return removed_links;
}

// `wanted` with the ids of the outputs there are, `origin[i]` the position of
// wanted[i] among them (-1: a new pin). What no pin takes is gone.
void TakeOutputs(MLNode& loader, std::vector<NodePin> wanted, const std::vector<int>& origin, int& next_pin_id,
                 std::vector<GonePin>& gone) {
    std::vector<bool> kept(loader.outputs.size(), false);
    for (size_t i = 0; i < wanted.size(); ++i) {
        const bool stays = origin[i] >= 0 && !kept[static_cast<size_t>(origin[i])];
        wanted[i].id = stays ? loader.outputs[static_cast<size_t>(origin[i])].id : next_pin_id++;
        if (stays) kept[static_cast<size_t>(origin[i])] = true;
    }
    for (size_t i = 0; i < kept.size(); ++i)
        if (!kept[i])
            gone.push_back({loader.id, {loader.outputs[i].id, loader.outputs[i].name, false},
                            "'" + loader.name + "' no longer gives " + loader.outputs[i].name});
    loader.outputs = std::move(wanted);
}

// The outputs brought in line with the saved list when another way than
// ApplyPinsChange changed it: a pin keeps its id by its name. True: changed.
bool SyncSavedPins(MLNode& loader, int& next_pin_id, std::vector<GonePin>& gone) {
    std::vector<NodePin> wanted = DataLoaderOutputs(loader);
    const auto same = [](const NodePin& a, const NodePin& b) {
        return a.name == b.name && a.type == b.type && a.description == b.description;
    };
    if (std::equal(wanted.begin(), wanted.end(), loader.outputs.begin(), loader.outputs.end(), same)) return false;
    std::vector<int> origin;
    for (const NodePin& pin : wanted) {
        // Of two pins with one name the second is the second.
        size_t at = 0;
        while (at < loader.outputs.size() &&
               (loader.outputs[at].name != pin.name || std::find(origin.begin(), origin.end(), static_cast<int>(at)) != origin.end()))
            ++at;
        origin.push_back(at == loader.outputs.size() ? -1 : static_cast<int>(at));
    }
    TakeOutputs(loader, std::move(wanted), origin, next_pin_id, gone);
    return true;
}

// The paired speech Data Input among `ancestors` when one is, else the first
// Data Input among them, in node order; null when none is.
const MLNode* DataInputAmong(const std::unordered_set<int>& ancestors, const std::vector<MLNode>& nodes) {
    const MLNode* first = nullptr;
    for (const auto& candidate : nodes) {
        if (candidate.type != NodeType::DataInput || ancestors.count(candidate.id) == 0) continue;
        if (IsPairedSpeechDataInput(candidate)) return &candidate;
        if (!first) first = &candidate;
    }
    return first;
}

// The columns of a set of recordings: the loaded file's, else those chosen on
// its Data Input.
cyxwiz::RecordingColumns RecordingColumnsFor(const MLNode& data_input) {
    const auto parameter = [&](const char* key) {
        const auto found = data_input.parameters.find(key);
        return found == data_input.parameters.end() ? std::string() : found->second;
    };
    const auto clips = cyxwiz::GraphAudioClipsOf(parameter("dataset_name"));
    if (clips && clips->manifest && clips->manifest->paired) return clips->manifest->columns;
    return {parameter("audio_filename_col"), parameter("audio_text_col"), parameter("audio_speaker_col"), parameter("audio_durations_col")};
}

// The pins a Data Loader starts with on recordings, whatever columns they read.
bool AreRecordingPins(const std::vector<cyxwiz::DataPin>& pins) {
    static const std::vector<cyxwiz::DataPin> of = cyxwiz::RecordingPins({});
    return std::equal(pins.begin(), pins.end(), of.begin(), of.end(),
                      [](const cyxwiz::DataPin& a, const cyxwiz::DataPin& b) { return a.name == b.name && a.type == b.type; });
}

// Asked every frame, of outputs that follow the saved list: their names tell
// most lists apart without reading the list again.
bool HasRecordingPins(const MLNode& loader) {
    static const std::vector<cyxwiz::DataPin> of = cyxwiz::RecordingPins({});
    return std::equal(loader.outputs.begin(), loader.outputs.end(), of.begin(), of.end(),
                      [](const NodePin& output, const cyxwiz::DataPin& pin) { return output.name == pin.name; }) &&
           AreRecordingPins(SavedPins(loader));
}

// The pins of `loader` that were made before the file's columns were known get
// them. True: one did.
bool NameRecordingColumns(MLNode& loader, const MLNode& source) {
    std::vector<cyxwiz::DataPin> pins = SavedPins(loader);
    const auto waits = [](const cyxwiz::DataPin& pin) { return pin.from == cyxwiz::DataPin::From::Columns && pin.columns.empty(); };
    if (!AreRecordingPins(pins) || std::none_of(pins.begin(), pins.end(), waits)) return false;
    const std::vector<cyxwiz::DataPin> named = cyxwiz::RecordingPins(RecordingColumnsFor(source));
    bool changed = false;
    for (size_t i = 0; i < pins.size(); ++i) {
        if (!waits(pins[i]) || waits(named[i])) continue;
        pins[i].columns = named[i].columns;
        changed = true;
    }
    if (changed) loader.parameters[cyxwiz::kPinsParameter] = cyxwiz::PinsText(pins);
    return changed;
}

}  // namespace

bool IsDatasetContractDataLoader(const MLNode& node) {
    return node.type == NodeType::DataLoader && !node.inputs.empty() && node.inputs.front().type == PinType::Dataset;
}

bool IsPairedSpeechDataInput(const MLNode& node) {
    if (node.type != NodeType::DataInput) return false;
    const auto category = node.parameters.find("file_category");
    return category != node.parameters.end() && category->second == "paired_speech";
}

bool IsPinContractParameter(const MLNode& node, const std::string& key) {
    const bool data_node =
        node.type == NodeType::DataInput || node.type == NodeType::DataSplit || node.type == NodeType::DataLoader;
    if (data_node && (key == "data_boundary_pin_contract" || key == "data_boundary_migration_required")) return true;
    return node.type == NodeType::DataLoader && key == cyxwiz::kPinsParameter;
}

bool HasSavedPins(const MLNode& node) {
    if (node.type != NodeType::DataLoader) return false;
    const auto pins = node.parameters.find(cyxwiz::kPinsParameter);
    return pins != node.parameters.end() && !pins->second.empty();
}

std::string SavedPinType(const MLNode& node, int pin) {
    const std::vector<cyxwiz::DataPin> pins = SavedPins(node);
    for (size_t i = 0; i < pins.size() && i < node.outputs.size(); ++i)
        if (node.outputs[i].id == pin) return pins[i].type;
    return {};
}

const MLNode* DataInputUpstreamOf(const MLNode& node, const std::vector<MLNode>& nodes,
                                  const std::vector<NodeLink>& links) {
    // Not the recordings an Audio Augmentation's own pins read.
    return DataInputAmong(cyxwiz::CollectAncestorNodeIds(node.id, cyxwiz::LinksOfRows(nodes, links)), nodes);
}

const MLNode* PairedSpeechSourceOf(const MLNode& node, const std::vector<MLNode>& nodes,
                                   const std::vector<NodeLink>& links) {
    const MLNode* source = DataInputUpstreamOf(node, nodes, links);
    return source && IsPairedSpeechDataInput(*source) ? source : nullptr;
}

std::vector<const MLNode*> DataLoadersOf(const MLNode& data_input, const std::vector<MLNode>& nodes,
                                         const std::vector<NodeLink>& links) {
    std::vector<const MLNode*> loaders;
    const auto reached = cyxwiz::CollectReachableNodeIds(data_input.id, links);
    for (const auto& node : nodes)
        if (node.type == NodeType::DataLoader && reached.count(node.id) > 0) loaders.push_back(&node);
    return loaders;
}

std::string DataLoaderPartsMismatch(const MLNode& loader, const std::vector<MLNode>& nodes,
                                    const std::vector<NodeLink>& links) {
    if (loader.type != NodeType::DataLoader || HasSavedPins(loader)) return {};
    const MLNode* source = PairedSpeechSourceOf(loader, nodes, links);
    if (!source) return {};
    return "'" + loader.name + "' gives Data and Labels, and '" + source->name +
           "' holds recordings with their texts, which leave the Data Loader by a pin each: choose Match to the data again "
           "in its Properties, then wire the pins";
}

void BuildDataLoaderOutputs(MLNode& node, int& next_pin_id) {
    node.outputs = DataLoaderOutputs(node);
    for (NodePin& pin : node.outputs) pin.id = next_pin_id++;
}

std::vector<bool> WiredOutputs(const MLNode& node, const std::vector<NodeLink>& links) {
    std::vector<bool> wired(node.outputs.size(), false);
    for (const NodeLink& link : links)
        for (size_t i = 0; i < wired.size(); ++i)
            if (node.outputs[i].id == link.from_pin) wired[i] = true;
    return wired;
}

std::vector<std::string> ApplyPinsChange(MLNode& loader, const cyxwiz::PinsChange& change,
                                         const std::vector<MLNode>& nodes, std::vector<NodeLink>& links,
                                         int& next_pin_id) {
    std::vector<int> origin(change.pins.size(), -1);
    for (size_t before = 0; before < loader.outputs.size(); ++before) {
        const auto move = std::find_if(change.moves.begin(), change.moves.end(),
                                       [&](const cyxwiz::PinMove& m) { return m.from == static_cast<int>(before); });
        const int after = move == change.moves.end() ? static_cast<int>(before) : move->to;
        if (after >= 0 && static_cast<size_t>(after) < origin.size()) origin[static_cast<size_t>(after)] = static_cast<int>(before);
    }
    loader.parameters[cyxwiz::kPinsParameter] = cyxwiz::PinsText(change.pins);
    std::vector<GonePin> gone;
    TakeOutputs(loader, OutputsOf(change.pins), origin, next_pin_id, gone);
    return RemoveLinksOn(gone, nodes, links);
}

void RebuildDataBoundaryPins(MLNode& node, bool legacy_contract, int& next_pin_id) {
    if (node.type != NodeType::DataInput &&
        node.type != NodeType::DataSplit &&
        node.type != NodeType::DataLoader) {
        return;
    }

    node.inputs.clear();
    node.outputs.clear();
    const auto add_pin = [&](std::vector<NodePin>& pins,
                             PinType type,
                             const char* name,
                             bool is_input,
                             bool required,
                             const char* description) {
        NodePin pin;
        pin.id = next_pin_id++;
        pin.type = type;
        pin.name = name;
        pin.is_input = is_input;
        pin.is_required = required;
        pin.description = description;
        pins.push_back(std::move(pin));
    };

    if (legacy_contract) {
        node.parameters["data_boundary_pin_contract"] = "legacy.v1";
        node.parameters["data_boundary_migration_required"] = "true";
        if (node.type == NodeType::DataInput) {
            add_pin(node.outputs, PinType::Tensor, "Data", false, true,
                    "Preserved legacy feature output. Migrate the graph data boundary to use Dataset pins.");
            add_pin(node.outputs, PinType::Labels, "Labels", false, false,
                    "Preserved legacy label output. Migrate explicitly before saving as the Dataset contract.");
        } else if (node.type == NodeType::DataSplit) {
            add_pin(node.inputs, PinType::Tensor, "Data", true, true,
                    "Preserved legacy feature input.");
            add_pin(node.inputs, PinType::Labels, "Labels", true, true,
                    "Preserved legacy label input.");
            add_pin(node.outputs, PinType::Tensor, "Train Data", false, true,
                    "Preserved legacy training feature output.");
            add_pin(node.outputs, PinType::Labels, "Train Labels", false, false,
                    "Preserved legacy training label output.");
            add_pin(node.outputs, PinType::Tensor, "Val Data", false, false,
                    "Preserved legacy validation feature output.");
            add_pin(node.outputs, PinType::Labels, "Val Labels", false, false,
                    "Preserved legacy validation label output.");
            add_pin(node.outputs, PinType::Tensor, "Test Data", false, false,
                    "Preserved legacy held-out feature output.");
            add_pin(node.outputs, PinType::Labels, "Test Labels", false, false,
                    "Preserved legacy held-out label output.");
        } else {
            add_pin(node.inputs, PinType::Tensor, "Data", true, true,
                    "Preserved legacy unbatched feature input.");
            add_pin(node.inputs, PinType::Labels, "Labels", true, true,
                    "Preserved legacy unbatched label input.");
            add_pin(node.outputs, PinType::Tensor, "Data", false, true,
                    "Batched feature tensor.");
            add_pin(node.outputs, PinType::Labels, "Labels", false, false,
                    "Batched labels for the loss target.");
        }
        return;
    }

    node.parameters["data_boundary_pin_contract"] = "dataset.v2";
    node.parameters.erase("data_boundary_migration_required");
    if (node.type == NodeType::DataInput) {
        add_pin(node.outputs, PinType::Dataset, "Dataset", false, true,
                "Loaded Dataset asset. Connect it to a named Data Split role input.");
    } else if (node.type == NodeType::DataSplit) {
        add_pin(node.inputs, PinType::Dataset, "Training Dataset", true, true,
                "Required Training source. Missing roles are derived only from this Dataset.");
        add_pin(node.inputs, PinType::Dataset, "Validation Dataset", true, false,
                "Optional external Validation/Dev Dataset preserved in full.");
        add_pin(node.inputs, PinType::Dataset, "Test Dataset", true, false,
                "Optional external held-out Test Dataset preserved in full.");
        add_pin(node.outputs, PinType::Dataset, "Partitions", false, true,
                "Resolved Train/Validation/Test partitions and manifest.");
    } else {
        add_pin(node.inputs, PinType::Dataset, "Partitions", true, true,
                "Resolved partition contract from Data Split.");
        BuildDataLoaderOutputs(node, next_pin_id);
    }
}

std::vector<RemovedPin> SyncNamedInputPins(MLNode& node, int& next_pin_id) {
    std::vector<RemovedPin> removed;
    const auto* declared = cyxwiz::NamedInputsOf(node.type);
    if (!declared) return removed;
    auto names = cyxwiz::NamedInputNames(node.parameters, *declared);
    if (names.size() > declared->max_count) names.resize(declared->max_count);
    if (node.inputs.size() > names.size()) {
        // A shorter list that only left names out takes their pins, and every
        // other pin keeps its link. One that changed other names too says
        // nothing about which input went: the last ones go.
        std::vector<NodePin> kept, gone;
        for (const auto& pin : node.inputs) {
            const bool stays = kept.size() < names.size() && pin.name == names[kept.size()];
            (stays ? kept : gone).push_back(pin);
        }
        if (kept.size() < names.size()) {
            const auto end = node.inputs.begin() + static_cast<std::ptrdiff_t>(names.size());
            kept.assign(node.inputs.begin(), end);
            gone.assign(end, node.inputs.end());
        }
        for (const auto& pin : gone) removed.push_back({pin.id, pin.name, true});
        node.inputs = std::move(kept);
    }
    for (size_t i = 0; i < names.size(); ++i) {
        if (i == node.inputs.size()) {
            NodePin pin;
            pin.id = next_pin_id++;
            pin.type = declared->pin_type;
            pin.is_input = true;
            node.inputs.push_back(std::move(pin));
        }
        NodePin& pin = node.inputs[i];
        if (pin.name == names[i]) continue;
        pin.name = names[i];
        pin.description = cyxwiz::NamedInputPinDescription(*declared, names[i]);
    }
    return removed;
}

std::string RemoveNamedInput(MLNode& node, size_t index, RemovedPin& removed) {
    const auto* declared = cyxwiz::NamedInputsOf(node.type);
    if (!declared) return "The inputs of '" + node.name + "' are fixed.";
    if (std::string why = cyxwiz::RemoveNamedInput(node.parameters, *declared, index); !why.empty()) return why;
    if (index < node.inputs.size()) {
        const auto pin = node.inputs.begin() + static_cast<std::ptrdiff_t>(index);
        removed = {pin->id, pin->name, true};
        node.inputs.erase(pin);
    }
    return {};
}

PinSyncResult SyncParameterDrivenPins(std::vector<MLNode>& nodes, std::vector<NodeLink>& links, int& next_pin_id,
                                      int category_changed) {
    PinSyncResult result;
    std::vector<GonePin> gone;
    std::vector<MLNode*> loaders;
    for (auto& node : nodes) {
        const size_t inputs = node.inputs.size();
        for (auto& pin : SyncNamedInputPins(node, next_pin_id))
            gone.push_back({node.id, pin,
                            cyxwiz::NamedInputRemovedReason(*cyxwiz::NamedInputsOf(node.type), pin.name, node.name)});
        result.pins_changed = result.pins_changed || node.inputs.size() != inputs;
        // A fitting node's State pin follows its Mode: an output in Fit +
        // Transform, an input in Transform Only (fitted_state_link.h).
        const int pins_before = next_pin_id;
        const std::vector<int> state_gone = cyxwiz::SyncFittedStatePins(node, next_pin_id);
        if (!state_gone.empty() || next_pin_id != pins_before) {
            result.pins_changed = true;
            const bool state_out = std::any_of(node.outputs.begin(), node.outputs.end(),
                                               [](const NodePin& pin) { return pin.type == PinType::State; });
            for (const int id : state_gone)
                gone.push_back({node.id, {id, "State", state_out},
                                "the Mode of '" + node.name + "' moved its State pin"});
        }
        if (!IsDatasetContractDataLoader(node)) continue;
        // The saved pins are the node's own; so are Data and Labels once they
        // took the place of a list that was removed.
        if (SyncSavedPins(node, next_pin_id, gone)) result.pins_changed = true;
        if (!HasSavedPins(node) || HasRecordingPins(node)) loaders.push_back(&node);
    }
    // A Data Loader starts with the pins its data has: a pin each for the
    // columns of recordings with their texts, else Data and Labels. Every
    // frame: the links read twice (the incoming map and the linked output pins,
    // O(L)) and one ancestor walk and one pass over the nodes per Data Loader
    // that still has such pins: O(N + L + K (N + L)).
    if (!loaders.empty()) {
        const cyxwiz::IncomingNodeMap incoming = cyxwiz::BuildIncomingNodeMap(links);
        std::unordered_set<int> linked_outputs;
        linked_outputs.reserve(links.size());
        for (const auto& link : links) linked_outputs.insert(link.from_pin);
        for (MLNode* loader : loaders) {
            const auto ancestors = cyxwiz::CollectAncestorNodeIds(loader->id, incoming);
            const MLNode* source = DataInputAmong(ancestors, nodes);
            if (!source) continue;  // no Data Input reaches it: its pins stay
            const bool recordings = IsPairedSpeechDataInput(*source);
            if (recordings == HasSavedPins(*loader)) {
                if (recordings && NameRecordingColumns(*loader, *source)) {
                    SyncSavedPins(*loader, next_pin_id, gone);
                    result.pins_changed = true;
                }
                continue;
            }
            const bool forced = category_changed >= 0 && ancestors.count(category_changed) > 0;
            if (!recordings && !forced) continue;  // a table's list is its node's own, however its pins are called
            const bool wired = std::any_of(loader->outputs.begin(), loader->outputs.end(),
                                           [&](const NodePin& pin) { return linked_outputs.count(pin.id) > 0; });
            if (wired && !forced) continue;  // kept, wires and all; Compile names what does not fit
            const std::string reason = "'" + source->name + (recordings ? "' now gives recordings with their texts, which have pins of their own"
                                                                        : "' no longer gives recordings with their texts");
            for (const auto& pin : loader->outputs) gone.push_back({loader->id, {pin.id, pin.name, false}, reason});
            if (recordings) loader->parameters[cyxwiz::kPinsParameter] = cyxwiz::PinsText(cyxwiz::RecordingPins(RecordingColumnsFor(*source)));
            else loader->parameters.erase(cyxwiz::kPinsParameter);
            BuildDataLoaderOutputs(*loader, next_pin_id);
            result.pins_changed = true;
        }
    }
    if (!gone.empty()) result.removed_links = RemoveLinksOn(gone, nodes, links);
    return result;
}

}  // namespace gui
