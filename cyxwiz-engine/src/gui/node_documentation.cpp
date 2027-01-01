#include "node_documentation.h"
#include "../core/dense_optimizer_node.h"
#include "../core/node_metadata_registry.h"
#include "../core/parameter_visibility.h"
#include "ui_tokens.h"
#include <imgui.h>

namespace gui {

NodeDocumentationManager& NodeDocumentationManager::Instance() {
    static NodeDocumentationManager instance;
    return instance;
}

NodeDocumentationManager::NodeDocumentationManager() {
    InitializeDocumentation();
}

const NodeDocumentation* NodeDocumentationManager::GetDocumentation(NodeType type) const {
    auto it = docs_.find(type);
    if (it != docs_.end()) {
        return &it->second;
    }
    return nullptr;
}

void NodeDocumentationManager::RenderTooltip(NodeType type) {
    auto& registry = cyxwiz::NodeMetadataRegistry::Instance();
    registry.Initialize();
    RenderTooltip(registry.GetMetadata(type), GetDocumentation(type));
}

void NodeDocumentationManager::RenderTooltip(const cyxwiz::NodeMetadata* metadata,
                                             const NodeDocumentation* doc) {
    if (!metadata && !doc) return;

    const std::string title = metadata ? metadata->name : doc->title;
    const std::string category = metadata
        ? cyxwiz::GetCategoryDisplayName(metadata->category)
        : doc->category;
    const std::string brief = metadata
        ? metadata->brief_description
        : doc->description;
    const std::string details = metadata
        ? metadata->help_text
        : std::string{};
    const std::string usage = metadata
        ? metadata->example_usage
        : doc->usage;

    const cyxwiz::ui::Tokens& t = cyxwiz::ui::CurrentTokens();
    ImGui::BeginTooltip();

    // Title with category
    ImGui::TextColored(t.accent_text, "%s", title.c_str());
    ImGui::SameLine();
    ImGui::TextDisabled("[%s]", category.c_str());

    ImGui::Separator();

    // Every line wraps at one width, so a long parameter description or
    // usage line cannot stretch the tooltip across the screen.
    ImGui::PushTextWrapPos(ImGui::GetFontSize() * 30.0f);

    // Description
    if (!brief.empty()) {
        ImGui::TextWrapped("%s", brief.c_str());
    }
    if (!details.empty() && details != brief) {
        ImGui::Spacing();
        ImGui::TextWrapped("%s", details.c_str());
    }

    // Parameters
    if (metadata && !metadata->parameters.empty()) {
        ImGui::Spacing();
        ImGui::TextColored(t.text_bright, "Parameters:");
        for (const auto& param : metadata->parameters) {
            const std::string& label = param.display_name.empty()
                ? param.name
                : param.display_name;
            ImGui::Bullet();
            // A field that follows another one is required only when it is
            // shown, so no star: the words say when (TOFIX274).
            const std::string when = cyxwiz::ParameterShownWhen(metadata->type, param.name);
            ImGui::Text("%s%s", label.c_str(), param.required && when.empty() ? " *" : "");
            ImGui::SameLine();
            if (when.empty())
                ImGui::TextDisabled("- %s", param.description.c_str());
            else
                ImGui::TextDisabled("- %s Shown when %s%s.", param.description.c_str(), when.c_str(),
                                    param.required ? ", and required then" : "");
        }
    } else if (doc && !doc->parameters.empty()) {
        ImGui::Spacing();
        ImGui::TextColored(t.text_bright, "Parameters:");
        for (const auto& param : doc->parameters) {
            ImGui::Bullet();
            ImGui::Text("%s", param.first.c_str());
            ImGui::SameLine();
            ImGui::TextDisabled("- %s", param.second.c_str());
        }
    }

    // Legacy documentation remains a fallback for types not represented in
    // the authoritative metadata registry.
    if (!metadata && doc && !doc->tips.empty()) {
        ImGui::Spacing();
        ImGui::TextColored(t.text_bright, "Tips:");
        for (const auto& tip : doc->tips) {
            ImGui::Bullet();
            ImGui::Text("%s", tip.c_str());
        }
    }

    // Usage example
    if (!usage.empty()) {
        ImGui::Spacing();
        ImGui::TextColored(t.text_bright, "Usage:");
        ImGui::TextDisabled("%s", usage.c_str());
    }

    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

bool NodeDocumentationManager::RenderHelpMarker(NodeType type) {
    ImGui::TextDisabled("(?)");
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
        RenderTooltip(type);
        return true;
    }
    return false;
}

void NodeDocumentationManager::RenderCompactTooltip(NodeType type) {
    const NodeDocumentation* doc = GetDocumentation(type);
    if (!doc) return;

    ImGui::BeginTooltip();
    ImGui::Text("%s", doc->title.c_str());
    ImGui::PushTextWrapPos(300.0f);
    ImGui::TextDisabled("%s", doc->description.c_str());
    ImGui::PopTextWrapPos();
    ImGui::EndTooltip();
}

const char* NodeDocumentationManager::GetCategoryName(NodeType type) {
    if (cyxwiz::IsSupportedOptimizerNodeType(type)) return "Optimizers";
    switch (type) {
        // Core Layers
        case NodeType::Dense:
        case NodeType::LengthRegulator:
        case NodeType::MonotonicAlignment:
        case NodeType::DurationAverage:
        case NodeType::ApplyMask:
        case NodeType::CosineDense:
        case NodeType::PairedEmbeddings:
            return "Core Layers";

        // Convolutional
        case NodeType::Conv1D:
        case NodeType::Conv2D:
        case NodeType::Conv3D:
        case NodeType::DepthwiseConv2D:
            return "Convolutional";

        // Pooling
        case NodeType::MaxPool2D:
        case NodeType::AvgPool2D:
        case NodeType::MaxPool1D:
        case NodeType::AvgPool1D:
        case NodeType::GlobalMaxPool:
        case NodeType::GlobalAvgPool:
        case NodeType::AttentivePool:
        case NodeType::AdaptiveAvgPool:
            return "Pooling";

        // Normalization
        case NodeType::BatchNorm:
        case NodeType::LayerNorm:
        case NodeType::GroupNorm:
        case NodeType::InstanceNorm:
        case NodeType::SqueezeExcitation:
            return "Normalization";

        // Regularization
        case NodeType::Dropout:
        case NodeType::Flatten:
            return "Regularization";

        // Recurrent
        case NodeType::RNN:
        case NodeType::LSTM:
        case NodeType::GRU:
        case NodeType::TimeDistributed:
        case NodeType::Embedding:
            return "Recurrent";

        // Attention
        case NodeType::MultiHeadAttention:
        case NodeType::CrossAttention:
        case NodeType::LinearAttention:
        case NodeType::TransformerEncoder:
        case NodeType::CyxTransformerDecoder:
        case NodeType::TransformerDecoder:
        case NodeType::PositionalEncoding:
            return "Attention";

        // Activations
        case NodeType::ReLU:
        case NodeType::LeakyReLU:
        case NodeType::PReLU:
        case NodeType::ELU:
        case NodeType::SELU:
        case NodeType::GELU:
        case NodeType::Swish:
        case NodeType::Mish:
        case NodeType::Hardswish:
        case NodeType::Hardsigmoid:
        case NodeType::ReLU6:
        case NodeType::Sigmoid:
        case NodeType::Tanh:
        case NodeType::Softmax:
            return "Activation";

        // Shape Operations
        case NodeType::Reshape:
        case NodeType::Permute:
        case NodeType::Squeeze:
        case NodeType::Unsqueeze:
        case NodeType::View:
        case NodeType::Split:
            return "Shape Operations";

        // Merge Operations
        case NodeType::Concatenate:
        case NodeType::Add:
        case NodeType::Multiply:
        case NodeType::Average:
            return "Merge Operations";

        case NodeType::TensorSum:
        case NodeType::TensorMean:
        case NodeType::TensorMax:
        case NodeType::TensorMin:
        case NodeType::TensorProd:
        case NodeType::TensorVar:
        case NodeType::TensorStd:
        case NodeType::TensorBroadcastTo:
        case NodeType::TensorExpand:
        case NodeType::TensorIndexSelect:
        case NodeType::TensorPow:
        case NodeType::TensorSqrt:
        case NodeType::TensorExp:
        case NodeType::TensorLog:
        case NodeType::TensorAbs:
        case NodeType::TensorSign:
        case NodeType::TensorClip:
        case NodeType::TensorDot:
        case NodeType::TensorBatchMatMul:
        case NodeType::TensorCompare:
        case NodeType::TensorLogicalMask:
            return "Tensor Operations";

        // Output
        case NodeType::Output:
            return "Output";

        // Loss Functions
        case NodeType::MSELoss:
        case NodeType::CrossEntropyLoss:
        case NodeType::BCELoss:
        case NodeType::BCEWithLogits:
        case NodeType::L1Loss:
        case NodeType::SmoothL1Loss:
        case NodeType::HuberLoss:
        case NodeType::NLLLoss:
        case NodeType::PreferencePairLoss:
        case NodeType::CoxLoss:
        case NodeType::SISDRLoss:
        case NodeType::MultiResolutionStftLoss:
        case NodeType::AngularMarginLoss:
        case NodeType::MatchingPairsLoss:
        case NodeType::SoftDiceLoss:
        case NodeType::TverskyLoss:
        case NodeType::JaccardLoss:
            return "Loss Functions";

        // LR Schedulers
        case NodeType::StepLR:
        case NodeType::CosineAnnealing:
        case NodeType::ReduceOnPlateau:
        case NodeType::ExponentialLR:
        case NodeType::WarmupScheduler:
            return "LR Schedulers";

        // Regularization Nodes
        case NodeType::L1Regularization:
        case NodeType::L2Regularization:
        case NodeType::ElasticNet:
            return "Regularization";

        // Utility
        case NodeType::Lambda:
        case NodeType::Identity:
        case NodeType::Constant:
        case NodeType::Parameter:
            return "Utility";

        // Data Pipeline
        case NodeType::DataLoader:
        case NodeType::DataSplit:
        case NodeType::Normalize:
        case NodeType::OneHotEncode:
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
        case NodeType::QualityAnalyzer:
            return "Data Pipeline";

        default:
            return "Other";
    }
}

void NodeDocumentationManager::InitializeDocumentation() {
    // ===== Core Layers =====
    docs_[NodeType::Dense] = {
        "Dense (Fully Connected)",
        "A fully connected neural network layer where every input is connected to every output. "
        "Also known as Linear layer in PyTorch or Dense in Keras.",
        "Connect after any layer that outputs a 1D tensor, or after Flatten for 2D+ inputs.",
        {
            {"units", "Number of output neurons"},
            {"activation", "Optional activation function to apply"},
            {"use_bias", "Whether to add a learnable bias term"}
        },
        {
            "For image classification, use after Flatten layer",
            "Last Dense should match number of classes for classification"
        },
        "Core Layers"
    };

    docs_[NodeType::CosineDense] = {
        "Cosine Dense",
        "Says how well the direction of its input fits each class, from -1 to 1, times a scale. How large the "
        "input is (how loud or long a voice is) does not count.",
        "output c = scale x cos(x, w_c), no bias. A Softmax over it gives each class's share, as after a Dense.",
        {
            {"classes", "One for each Train class (counted from the data when the graph compiles), or typed"},
            {"num_classes", "The number of classes, when typed"},
            {"scale", "How sharp the choice between classes is (30 is usual); an Angular Margin Loss reads it from here"}
        },
        {
            "Last in a model that tells people apart: Dense(192) -> Cosine Dense -> Angular Margin Loss",
            "Comparing two recordings uses the layer before it, not its classes",
            "Its width has to be the number of Train classes"
        },
        "Core Layers"
    };

    docs_[NodeType::PairedEmbeddings] = {
        "Paired Embeddings",
        "Ends two encoders that learn which rows belong together, such as recordings and their texts. Both sides are "
        "scaled to length 1 and leave together, with the learned scale of their scores, for a Matching Pairs Loss.",
        "score of row i of A with row j of B = scale x cos(A_i, B_j), plus a learned bias in the Sigmoid form",
        {
            {"form", "Sigmoid (each pair on its own) or Softmax (each row picks its partner in the batch)"},
            {"start_scale", "The scale training starts from, above 0 and at most 100 (10 is usual, 14.29 for Softmax)"},
            {"start_bias", "The bias training starts from (Sigmoid only; -10 is usual)"}
        },
        {
            "End both encoders with a Dense of the same size",
            "Give each side its own part of the row: a part that reaches both gives the answer away",
            "The Matching Pairs Loss after it takes the form from here",
            "Weight decay and a regularization node leave the scale and the bias alone"
        },
        "Core Layers"
    };

    // ===== Convolutional Layers =====
    docs_[NodeType::Conv1D] = {
        "Conv1D",
        "1D convolution over a sequence: slides a kernel along the length to extract local "
        "patterns. Put it first for time-series windows, audio features or table rows (channel-major "
        "rows), or after an Embedding for text or any other layer that gives steps. An LSTM, attention or Layer "
        "Norm can read its steps; end them with Flatten or Global Avg / Max Pool before Dense. "
        "When the batch carries each row's length (Whole clip audio, padded token rows) a row reads only its "
        "own steps and its outputs after its own are 0.",
        "[L, C] -> [floor((L + 2p - d(k - 1) - 1) / s) + 1, filters], as torch.nn.Conv1d on (batch, "
        "channels, length) with dilation d and groups.",
        {
            {"filters", "Number of output channels/filters; a multiple of groups"},
            {"kernel_size", "Size of the sliding window"},
            {"stride", "Step size between kernel applications"},
            {"padding", "Zero-padding added to both sides ('same': dilation (k - 1) / 2)"},
            {"dilation", "Steps between the kernel's taps (1: neighbours); TCN and TDNN layers grow it"},
            {"groups", "Channel groups, dividing input and output channels; the input channels: depthwise"},
            {"use_bias", "A learned value per output channel; off when a BatchNorm follows"}
        },
        {
            "padding='same' with stride 1 keeps the sequence length (odd kernels); an even kernel needs 'valid'",
            "Text CNN: kernels 3, 4 and 5 side by side over one Embedding, each into a Global Max Pool, joined by a "
            "Concatenate"
        },
        "Convolutional"
    };

    docs_[NodeType::Conv2D] = {
        "Conv2D",
        "2D convolution layer for image data. Slides a 2D kernel across the input image "
        "to extract spatial features. The foundation of CNNs for computer vision.",
        "Input shape: (batch, channels, height, width). Output: (batch, out_channels, new_h, new_w).",
        {
            {"filters", "Number of output channels/filters"},
            {"kernel_size", "Size of the 2D kernel (e.g., 3 for 3x3)"},
            {"stride", "Step size (e.g., 2 for downsampling)"},
            {"padding", "Zero-padding around the input"},
            {"use_bias", "A learned value per output channel; off when a BatchNorm follows"}
        },
        {
            "3x3 kernels are most common and efficient",
            "Use stride=2 instead of pooling for modern architectures",
            "Increase filters as you go deeper in the network"
        },
        "Convolutional"
    };

    docs_[NodeType::Conv3D] = {
        "Conv3D",
        "3D convolution for volumes: CT or MRI scans, voxel grids, short clips with time as depth. "
        "Slides a cubic kernel through depth, height and width.",
        "[D,H,W,C] -> [D',H',W',filters], as torch.nn.Conv3d(C, filters, k, stride, padding): each axis "
        "X' = (X + 2p - k) / s + 1. Set the Data Input's shape to [D, H, W, C]; each row holds the volume "
        "channel by channel (torch x.view(N, C, D, H, W)). First model layer or after another Conv3D; "
        "end the section with Flatten before Dense.",
        {
            {"filters", "Number of output channels"},
            {"kernel_size", "Cubic kernel size (3 means 3x3x3)"},
            {"stride", "Step size on every axis"},
            {"padding", "'same' keeps D, H and W at stride 1 (odd kernels); 'valid' adds none"},
            {"use_bias", "A learned value per output channel; off when a BatchNorm follows"}
        },
        {
            "A k x k x k kernel has C x k^3 weights per filter: start with few filters",
            "Use stride 2 to shrink the volume before Flatten, which keeps the Dense head small",
            "Code export does not cover Conv3D yet; train it in Studio"
        },
        "Convolutional"
    };

    docs_[NodeType::DepthwiseConv2D] = {
        "Depthwise Conv2D",
        "Convolves each input channel with its own depth_multiplier kernels. Far fewer weights than "
        "Conv2D; used in MobileNet and EfficientNet.",
        "[H,W,C] -> [H',W',C*M], as torch.nn.Conv2d(C, C*M, k, groups=C): output channel c*M + m "
        "sees only input channel c. H' = floor((H + 2p - k) / s) + 1.",
        {
            {"kernel_size", "Square kernel size k"},
            {"stride", "Step size s"},
            {"padding", "same ((k-1)/2, odd k) or valid (0)"},
            {"depth_multiplier", "Output channels per input channel M"},
            {"use_bias", "A learned value per output channel; off when a BatchNorm follows"}
        },
        {
            "Follow with 1x1 Conv2D (pointwise) for full depthwise separable conv",
            "Reduces parameters by ~8-9x compared to standard conv"
        },
        "Convolutional"
    };

    // ===== Pooling Layers =====
    docs_[NodeType::MaxPool2D] = {
        "MaxPool2D",
        "Downsamples by taking the maximum value in each pooling window. "
        "Provides translation invariance and reduces spatial dimensions.",
        "Commonly used with 2x2 kernel and stride 2 to halve dimensions.",
        {
            {"pool_size", "Size of the pooling window (e.g., 2 for 2x2)"},
            {"stride", "Step between windows (default: same as pool_size)"},
            {"padding", "Cells added on every side first, at most half the pool size (0 = none)"}
        },
        {
            "Preserves strong activations, good for detecting features",
            "Consider stride in Conv2D as alternative in modern architectures"
        },
        "Pooling"
    };

    docs_[NodeType::AvgPool2D] = {
        "AvgPool2D",
        "Downsamples by taking the average value in each pooling window. "
        "Smoother than max pooling, preserves more spatial information.",
        "Similar to MaxPool2D but averages instead of taking maximum.",
        {
            {"pool_size", "Size of the pooling window"},
            {"stride", "Step between windows"},
            {"padding", "Zero cells added on every side first, counted in the average; at most half the pool size"}
        },
        {
            "Better for regression tasks where all values matter",
            "Less aggressive than max pooling"
        },
        "Pooling"
    };

    docs_[NodeType::MaxPool1D] = {
        "Max Pool 1D",
        "Downsamples a sequence along its steps by keeping each window's largest value: a Conv1D's output, "
        "or the steps of any other layer.",
        "[L, C] -> [floor((L + 2p - k) / s) + 1, C], as torch.nn.MaxPool1d; the gradient goes to the first "
        "step holding the window's maximum. With each row's length in the batch, a row's windows read only "
        "its own steps.",
        {
            {"pool_size", "Window width along the steps"},
            {"stride", "Step between windows (torch's default: the pool size)"},
            {"padding", "Steps added at each end, never the maximum; at most half the pool size"}
        },
        {
            "Halve the steps between Conv1D layers: pool_size 2, stride 2",
            "Raw-waveform and mel CNNs (M5-style) pool after each convolution block"
        },
        "Pooling"
    };

    docs_[NodeType::AvgPool1D] = {
        "Avg Pool 1D",
        "Downsamples a sequence along its steps by averaging each window: a Conv1D's output, or the steps of "
        "any other layer.",
        "[L, C] -> [floor((L + 2p - k) / s) + 1, C], as torch.nn.AvgPool1d (zero padding counted: the sum "
        "over pool_size). With each row's length in the batch, a row's windows read only its own steps.",
        {
            {"pool_size", "Window width along the steps"},
            {"stride", "Step between windows (torch's default: the pool size)"},
            {"padding", "Zero steps added at each end, counted in the average; at most half the pool size"}
        },
        {
            "Smoother than max pooling: every step of the window counts",
            "TDNN and x-vector models average frames between layers"
        },
        "Pooling"
    };

    docs_[NodeType::GlobalMaxPool] = {
        "Global Max Pooling",
        "Takes each channel's maximum over its height and width (or over the sequence length after "
        "Conv1D), or each feature's maximum over a sequence's steps (audio features, token vectors, a "
        "recurrent or attention layer's steps). Ends the convolution section or the sequence the way "
        "Flatten does, with one value per channel.",
        "[H,W,C] -> [C] or [L,C] -> [C], as torch adaptive_max_pool2d / adaptive_max_pool1d(x, 1)"
        ".flatten(1); a sequence's [steps,F] -> [F], as x.max(dim=1).values over each row's own steps when the "
        "batch carries the lengths (the padding never wins). The gradient goes to the first position "
        "holding the maximum.",
        {},
        {
            "Max-over-time pooling for text CNNs: Embedding -> Conv1D -> ReLU -> Global Max Pool",
            "Whole clip audio: MFCC -> Normalize -> Global Max Pool -> Dense",
            "Far fewer Dense weights than Flatten: C inputs"
        },
        "Pooling"
    };

    docs_[NodeType::GlobalAvgPool] = {
        "Global Average Pooling",
        "Averages each channel over its height and width, or each feature over a sequence's steps "
        "(audio features, token vectors, a recurrent or attention layer's steps). Ends the convolution "
        "section or the sequence the way Flatten does, with one value per channel. Used by ResNet and "
        "EfficientNet; with Statistics Mean + std it is the statistics pooling of speaker and sound "
        "models (x-vector).",
        "[H,W,C] -> [C], as torch adaptive_avg_pool2d(x, 1).flatten(1); a sequence's [steps,F] -> [F], "
        "x.mean(dim=1) over each row's own steps when the batch carries the lengths (the padding is never "
        "read). Mean + std gives [2F]: the means, then the population stds, sqrt(variance + 1e-5).",
        {},
        {
            "Place it after the last convolution block, before Dense",
            "Whole clip audio: MFCC -> Normalize -> Global Avg Pool (Mean + std) -> Dense",
            "Far fewer Dense weights than Flatten: C inputs instead of H x W x C"
        },
        "Pooling"
    };

    docs_[NodeType::AttentivePool] = {
        "Attentive Pool",
        "The mean and the spread of each channel over time, where the model learns which moments count: a clear "
        "vowel more than a breath. Ends a sequence with one row of numbers, the pooling of speaker models such "
        "as ECAPA-TDNN.",
        "[steps, C] -> [2C]. Per channel: weights = Softmax over the clip's own steps of Dense(C)(Tanh("
        "Dense(attention size)(step))); the weighted mean, then sqrt(weighted variance + 1e-5). The padding is "
        "never read when the batch carries each row's length.",
        {
            {"attention_size", "Width of the layer that weighs the moments (128 is usual)"},
            {"context", "Weigh each moment against the clip's own mean and spread too"}
        },
        {
            "After the last Conv1D block, before the Dense that gives the embedding",
            "Global Avg Pool with Mean + std is the same with every moment weighing the same"
        },
        "Pooling"
    };

    docs_[NodeType::AdaptiveAvgPool] = {
        "Adaptive Average Pooling",
        "Average-pools a feature map to a fixed output_size x output_size, whatever its input size.",
        "[H,W,C] -> [s,s,C], as torch.nn.AdaptiveAvgPool2d(s): cell i averages rows floor(i*H/s) to "
        "ceil((i+1)*H/s) - 1 and the same columns; bins may overlap.",
        {
            {"output_size", "Output height and width s"}
        },
        {
            "output_size 1 is a global average pool that keeps [1,1,C]; Flatten then gives C",
            "Before Flatten it fixes the Dense input size: s x s x C"
        },
        "Pooling"
    };

    // ===== Normalization Layers =====
    docs_[NodeType::BatchNorm] = {
        "Batch Normalization",
        "Normalizes activations by mini-batch statistics. Stabilizes training, "
        "allows higher learning rates, and provides slight regularization.",
        "Place after convolution/dense, before or after activation (debated). The channels or features come from its "
        "input. After a Conv1D: one mean and variance per channel over the batch and the steps, each row's own "
        "steps only when the batch carries the lengths.",
        {
            {"momentum", "Running statistics momentum (default: 0.1)"},
            {"eps", "Small constant for numerical stability"}
        },
        {
            "Essential for deep networks - enables training very deep models",
            "Has different behavior in training vs inference mode"
        },
        "Normalization"
    };

    docs_[NodeType::LayerNorm] = {
        "Layer Normalization",
        "Normalizes across the feature dimension rather than batch. "
        "Works with any batch size, essential for Transformers.",
        "Normalizes each sample independently.",
        {
            {"normalized_shape", "Shape of the normalized dimensions"},
            {"eps", "Numerical stability constant"}
        },
        {
            "Use in Transformers and RNNs",
            "Works with batch size 1 unlike BatchNorm"
        },
        "Normalization"
    };

    docs_[NodeType::GroupNorm] = {
        "Group Normalization",
        "Divides channels into groups and normalizes within each group. "
        "Combines benefits of LayerNorm and BatchNorm.",
        "Independent of batch size, good for small batch training.",
        {
            {"num_groups", "Number of groups to divide channels into"},
            {"num_channels", "Total number of input channels"},
            {"eps", "Positive numerical stability constant"},
            {"affine", "Learn one scale and bias per channel"}
        },
        {
            "Use when batch size is too small for BatchNorm",
            "32 groups is a common default"
        },
        "Normalization"
    };

    docs_[NodeType::SqueezeExcitation] = {
        "Squeeze-Excitation",
        "Scales each channel of a feature map, or of a sound's steps, by a learned value between 0 and 1, worked "
        "out from the channels' means: the model learns which channels matter for each image or recording.",
        "mean over the map (a sequence: over each row's own steps) -> Dense(hidden width) -> activation -> Dense(C) -> gate -> multiply.",
        {
            {"width_mode", "Hidden width from the channels / Reduction, or a typed number"},
            {"reduction", "The gate's hidden width is C / reduction, at least 1"},
            {"squeeze_channels", "The hidden width, when typed"},
            {"inner_activation", "ReLU, Hardswish or Swish between the two Dense steps"},
            {"gate", "Sigmoid or Hardsigmoid: one value between 0 and 1 per channel"},
            {"use_bias", "A bias on both Dense steps"}
        },
        {
            "After a convolution block, before the next one (SENet, MobileNetV3, EfficientNet; Conv1D blocks for sound)",
            "Adds few parameters: about 2 x C x C / reduction"
        },
        "Normalization"
    };

    docs_[NodeType::InstanceNorm] = {
        "Instance Normalization",
        "Normalizes each sample and channel independently. "
        "Popular in style transfer and image generation.",
        "Equivalent to GroupNorm with num_groups = num_channels.",
        {
            {"num_features", "Number of input channels"},
            {"eps", "Positive numerical stability constant"},
            {"affine", "Learn one scale and bias per channel"}
        },
        {
            "Standard for style transfer networks",
            "Removes instance-specific contrast"
        },
        "Normalization"
    };

    // ===== Regularization =====
    docs_[NodeType::Dropout] = {
        "Dropout",
        "Randomly sets a fraction of inputs to zero during training. "
        "Prevents overfitting by forcing redundant representations.",
        "Disabled during inference (model.eval()).",
        {
            {"rate", "Fraction of inputs to drop (0.0-1.0)"}
        },
        {
            "0.2-0.5 is typical for Dense layers",
            "Use after Dense or before output layer"
        },
        "Regularization"
    };

    docs_[NodeType::Flatten] = {
        "Flatten",
        "Reshapes multi-dimensional input to 1D. Required between Conv layers "
        "and Dense layers to convert spatial features to a vector.",
        "Preserves batch dimension: (N, C, H, W) -> (N, C*H*W); a Conv1D's (N, C, L) -> (N, C*L).",
        {},
        {
            "Place between last Conv/Pool and first Dense",
            "Consider GlobalAvgPool as alternative"
        },
        "Regularization"
    };

    // ===== Recurrent Layers =====
    docs_[NodeType::LSTM] = {
        "LSTM",
        "Long Short-Term Memory network for sequence modeling. Uses gates to "
        "control information flow. Engine training supports unidirectional and "
        "split-path bidirectional LSTM, with dropout between stacked layers.",
        "Input: [batch, sequence_length, features]. Output can retain all "
        "timesteps or select the final timestep.",
        {
            {"input_size", "Read-only input feature size derived from upstream"},
            {"hidden_size", "Number of hidden units"},
            {"num_layers", "Number of stacked LSTM layers"},
            {"bidirectional", "Run explicit forward and reverse LSTM branches (with padded rows the reverse branch reads each row backwards from its last real step)"},
            {"return_sequences", "Return all timesteps instead of only the final step (bidirectional: the forward direction's last step joined with the reverse direction's first; with padded rows each row's last real step)"},
            {"dropout", "Share of each stacked layer's outputs dropped while training (between layers, not after the last; off in validation, test and inference), as PyTorch; with 1 layer it does nothing"}
        },
        {
            "Use the Output pin; the legacy Hidden pin is not routed separately",
            "Dropout must be at least 0 and below 1"
        },
        "Recurrent"
    };

    docs_[NodeType::GRU] = {
        "GRU",
        "Gated Recurrent Unit - simplified LSTM with fewer parameters. "
        "Engine training supports unidirectional and split-path bidirectional "
        "execution, with dropout between stacked layers.",
        "Input: [batch, sequence_length, features]. Output can retain all "
        "timesteps or select the final timestep.",
        {
            {"input_size", "Read-only input feature size derived from upstream"},
            {"hidden_size", "Number of hidden units"},
            {"num_layers", "Number of stacked GRU layers"},
            {"bidirectional", "Run explicit forward and reverse GRU branches (with padded rows the reverse branch reads each row backwards from its last real step)"},
            {"return_sequences", "Return all timesteps instead of only the final step (bidirectional: the forward direction's last step joined with the reverse direction's first; with padded rows each row's last real step)"},
            {"dropout", "Share of each stacked layer's outputs dropped while training (between layers, not after the last; off in validation, test and inference), as PyTorch; with 1 layer it does nothing"}
        },
        {
            "Use the Output pin; the legacy Hidden pin is not routed separately"
        },
        "Recurrent"
    };

    docs_[NodeType::RNN] = {
        "Simple RNN",
        "Trainable simple (Elman) recurrent layer: h_t = act(W_ih x_t + b_ih + W_hh h_{t-1} + b_hh).",
        "Runs on the native neural provider (CUDA/OpenCL) when one serves the "
        "run's device, else on ArrayFire (the CPU option is ArrayFire's CPU "
        "backend), with tanh or relu nonlinearity and dropout between stacked "
        "layers; bidirectional runs forward and reverse branches on the device.",
        {
            {"input_size", "Input feature size per timestep (auto-derived)"},
            {"hidden_size", "Number of hidden units"},
            {"num_layers", "Number of stacked layers"},
            {"bidirectional", "Run explicit forward and reverse RNN branches (with padded rows the reverse branch reads each row backwards from its last real step)"},
            {"return_sequences", "Return every timestep instead of the final step (bidirectional: the forward direction's last step joined with the reverse direction's first; with padded rows each row's last real step)"},
            {"dropout", "Share of each stacked layer's outputs dropped while training (between layers, not after the last; off in validation, test and inference), as PyTorch; with 1 layer it does nothing"},
            {"nonlinearity", "Cell activation: tanh or relu"}
        },
        {
            "Trains on ArrayFire on the run's device (the CPU included), or on a native provider where one serves it: "
            "CUDA, or an OpenCL GPU for hidden sizes of 16 and more",
            "The placement audit shows which path was selected for the run, and the path expected on the device",
            "Under the Strict + path policy a run on an NVIDIA GPU (CUDA) is refused before it starts when this layer is known not to run on the NVIDIA provider; when its shapes are only known during the run, the run's compute path says at the end whether it did"
        },
        "Recurrent"
    };

    docs_[NodeType::Embedding] = {
        "Embedding",
        "Looks up trainable dense vectors for exact integer token IDs.",
        "Input is [sequence] or [batch, sequence]. Output appends embedding_dim. "
        "A configured padding row produces zeros and receives no gradient.",
        {
            {"num_embeddings", "Vocabulary size (number of unique tokens)"},
            {"embedding_dim", "Dimension of each dense token vector"},
            {"padding_idx", "Padding token id, or -1 to disable padding"},
            {"max_norm", "Optional per-row L2 norm cap; 0 disables clipping"},
            {"weights_file", "Optional pretrained Float32 text matrix"},
            {"freeze", "Keep loaded pretrained weights fixed during training"}
        },
        {
            "Vocabulary size must match the tokenizer's emitted token-id range",
            "Use the configuration dialog to inspect or build a matrix file"
        },
        "Recurrent"
    };

    docs_[NodeType::TimeDistributed] = {
        "TimeDistributed Dense",
        "Applies one shared bias-enabled Dense projection to every timestep.",
        "Input [batch, sequence, features] becomes [batch, sequence, units]. "
        "This node is a specific Dense sequence head, not a generic layer wrapper.",
        {{"units", "Per-timestep output features/classes"},
         {"tie_embedding", "Language-model head: reuse the upstream Embedding table (logits = h E^T, no bias)"}},
        {
            "Use after a sequence-producing recurrent or transformer layer",
            "All timesteps share the same weights and bias",
            "tie_embedding needs input width = embedding_dim and units = vocabulary size; PyTorch export does not cover this node yet"
        },
        "Recurrent"
    };

    // ===== Attention Layers =====
    docs_[NodeType::MultiHeadAttention] = {
        "Multi-Head Attention",
        "One CPU-backed unary self-attention block with multiple parallel heads.",
        "Current Studio execution uses Input as Query, Key, and Value. The legacy "
        "Key, Value, and Mask pins are reserved and fail closed when connected.",
        {
            {"embed_dim", "Total dimension of the model"},
            {"num_heads", "Number of parallel attention heads"},
            {"dropout", "Dropout on attention weights"},
            {"use_bias", "Whether attention projections use bias"}
        },
        {
            "embed_dim must be divisible by num_heads",
            "8 heads is typical, 12-16 for larger models"
        },
        "Attention"
    };

    docs_[NodeType::CrossAttention] = {
        "Cross-Attention",
        "Trainable attention of a Query sequence over a Key / Value sequence.",
        "Each Query position attends over the Key / Value sequence (softmax(Q K^T / sqrt(d)) V per head) "
        "with learned projections, as torch.nn.MultiheadAttention(query, key, value) with batch_first. "
        "Query, Key and Value usually come from different graph branches; the output has the Query's shape.",
        {
            {"embed_dim", "Feature width of Query, Key and Value"},
            {"num_heads", "Number of attention heads (embed_dim must divide evenly)"},
            {"dropout", "Dropout on the attention weights while training"},
            {"use_bias", "Bias in the attention projections"}
        },
        {
            "Link the same layer to Key and Value for the usual encoder memory input",
            "Query and Key may have different lengths; Key and Value must match",
            "Code export does not support Cross Attention yet"
        },
        "Attention"
    };

    docs_[NodeType::LengthRegulator] = {
        "Length Regulator",
        "Repeats each character's vector by its duration in frames (FastSpeech).",
        "Encodings [characters, D] in, Frames [frames, D] out: each row's characters in order, each repeated by "
        "its duration, then zero frames up to the batch's frame count. Training, Evaluate and Run Test read "
        "Durations (the Data Loader's durations pin with durations From a column, or a Monotonic Alignment's "
        "Durations in Align mode), so the frames match the recordings; Speak reads Predicted durations: frames "
        "per character = max(1, round((e^p - 1) x duration scale)), 0 after the text. Each row's frames are "
        "the sum of its durations, and the layers after it (a Transformer Encoder, the pools, Conv1D) read "
        "them, so the padded frames stay out. No weights; the gradient reaches the Encodings only.",
        {
            {"predicted_form", "What Predicted durations carry: log1p = log(1 + frames), frames = as they are; "
                               "must match the targets of the loss that trains the duration head"},
            {"duration_scale", "Speak only: multiplies each character's frames before rounding (0.25 to 4)"}
        },
        {
            "Lead its output through the layers after it into a loss on the Data Loader's audio pin: that loss "
            "decides the frames",
            "Wire a Time Distributed head with 1 unit to Predicted durations, trained by an MSE Loss on the "
            "durations with targets log1p, so the model can speak",
            "Both Encodings and Durations must come from the same text (the Data Loader's text and durations pins, "
            "or a Monotonic Alignment whose Means come from that text)"
        },
        "Core Layers"
    };

    docs_[NodeType::MonotonicAlignment] = {
        "Monotonic Alignment",
        "Finds each character's Mel frames while training (monotonic alignment search, Glow-TTS / Grad-TTS).",
        "Means [characters, F] and Frames [frames, F] in, Durations [characters] out. It scores every recording "
        "frame under every character's Mel mean (a unit-variance Gaussian) and keeps the path through the "
        "characters in order with the highest total score: every character gets at least one frame, and each "
        "row's durations sum to its frames; 0 after the text. For a table of texts and their recordings "
        "without a column of durations. No gradient flows through it: the Means learn through the prior loss. A graph: "
        "the encodings into a Time Distributed with as many units as the Mel node has bins give the Means; the "
        "Data Loader's audio pin through the Mel node gives the Frames; a Length Regulator of the Means by these "
        "Durations into an MSE Loss on the audio is the prior loss; a second Length Regulator of the encodings by "
        "these Durations leads the decoder into the L1 Loss on the audio; a duration head into an MSE Loss "
        "(targets log1p) whose Targets are these Durations teaches the model to speak. The search runs on the "
        "run's device.",
        {},
        {
            "Give the layer before Means as many units as the Mel node has bins",
            "Wire Frames from the Data Loader's audio pin through the Mel node, not through a layer of the model",
            "Leave the Data Loader's durations pin unwired in Align mode: this node gives the durations",
            "Every recording needs at least as many Mel frames as its text has characters; a smaller hop length "
            "on the Mel node gives more frames"
        },
        "Core Layers"
    };

    docs_[NodeType::DurationAverage] = {
        "Duration Average",
        "Averages the recordings' pitch over each character's frames (FastPitch).",
        "Values and Weights [frames, 1], Durations [characters] and Predicted [characters, 1] in, Average "
        "[characters, 1] out. Training, Evaluate and Run Test average the Values over each character's frames, "
        "weighted by the Weights; a character without a voiced frame gets 0. Speak has no recording and passes "
        "Predicted on in its place. No gradient flows through it: the pitch head learns through an MSE Loss whose "
        "Targets are this node's output. The output leads through a Conv1D or a Time Distributed as wide as the "
        "encodings into an Add with them, and the sum into the decoder's Length Regulator.",
        {},
        {
            "Wire Values and Weights from the Pitch node's two outputs",
            "The pitch head, the duration head and the aligner's Means read the text before the Add",
            "Give only the decoder's Length Regulator the sum, not the aligner's prior",
            "Without Predicted the model trains and Speak refuses it: add the pitch head before a long training",
            "0.1 is a good first weight for the pitch loss"
        },
        "Core Layers"
    };

    docs_[NodeType::ApplyMask] = {
        "Apply Mask",
        "The last step of a model that takes noise out of recordings: the model's mask on the noisy sound's spectrum, "
        "and back to sound.",
        "Mask [frames, frequencies] and Sound [samples, 1] in, Sound [samples, 1] out. The sound's short-time Fourier "
        "transform is multiplied by the mask, and its inverse gives a sound of the same length. The mask says how much "
        "of each frequency to keep at each moment. N FFT, window, hop and centring come from the Spectrogram the mask "
        "was made from, so there is one place to set them. No weights: the gradient flows through it into the mask.",
        {
            {"mask", "Magnitude: one value for each frequency (N FFT / 2 + 1 a frame), the noisy sound's phase kept. "
                     "Complex: twice as many, the real parts and then the imaginary ones, which can mend the phase too"}
        },
        {
            "The layer before it: Time Distributed with as many units as the Spectrogram has frequencies, then a "
            "Sigmoid (a Tanh for Complex)",
            "Wire Sound from the Audio Augmentation's output, the sound the model hears",
            "Give the Spectrogram a hop of a quarter of its window: with half of it the end of a clip is rough",
            "A Mel Spectrogram or an MFCC has no frequencies to put a mask on: use a Spectrogram",
            "Its output is the Prediction of every loss of the graph"
        },
        "Core Layers"
    };

    docs_[NodeType::Pitch] = {
        "Pitch",
        "Measures the pitch of the recordings, one value per Mel frame.",
        "One input, the Data Loader's audio pin, and two outputs: Pitch (normalized, 0 where unvoiced) and Voiced "
        "(1 or 0), both [frames, 1] on the frames of the Mel node on the same pin. The pitch is measured once, on "
        "the training device, and kept in the project's prepared audio set; changing a setting of the range measures "
        "it again. The mean and std come from the voiced frames of the Train recordings and are kept with the "
        "checkpoint. The run's log says the usual pitch it found for each speaker.",
        {
            {"fmin", "Lowest pitch looked for, Hz"},
            {"fmax", "Highest pitch looked for, Hz; at most a quarter of the sample rate"},
            {"voicing_threshold", "How regular a voiced frame must be, above 0 and below 1"},
            {"normalization", "per_speaker or whole_set"}
        },
        {
            "Wire both outputs to one Duration Average: no other layer may read them",
            "With several speakers, wire the Data Loader's speaker pin too, or choose Whole set",
            "If the log's usual pitch looks wrong for a voice, check the range first",
            "The PyTorch code takes pitch and voiced as two inputs of its forward: it does not measure them",
            "One Pitch node per graph"
        },
        "Audio"
    };

    docs_[NodeType::MelToAudio] = {
        "Mel to Audio",
        "Turns the model's Mel frames into sound.",
        "One input, Mel, and no output. Wire it from the layer whose loss reads the Data Loader's audio pin, beside "
        "that loss. Speak runs a typed text through the model to that layer, undoes the Normalize and the Mel node's "
        "scale, finds the frequencies back from the Mel bands and lets Griffin-Lim find a phase that fits. The bins, "
        "N FFT, hop length and sample rate come from the Mel Spectrogram node. Training leaves the node out: "
        "results, speed and saved weights are the same with and without it, and adding it or changing its settings "
        "does not stop a run from being resumed. A model with one output trained against the recordings speaks "
        "without it.",
        {
            {"griffin_lim_steps", "Phase corrections, 0 or more (more: closer, slower)"},
            {"momentum", "How far each step carries on from the one before, 0 to below 1"},
            {"refine_steps", "Steps that fit the frequencies to the Mel bands; 0 = off"}
        },
        {
            "With two outputs trained against the recordings (before and after a post-net), wire it from the one to "
            "hear",
            "Do not wire the Mel Spectrogram node itself: that is the recording's Mel, and Speak has only a text",
            "One Mel to Audio node per graph"
        },
        "Audio"
    };

    docs_[NodeType::LinearAttention] = {
        "Linear Attention",
        "Self-attention whose cost grows linearly with sequence length.",
        "Replaces softmax(Q K^T) with a kernel feature map phi, so each head summarises "
        "all keys and values once (phi(K)^T V) and every query reads that summary: "
        "O(length x head_dim^2) work instead of O(length^2). "
        "out_i = phi(q_i) S / (phi(q_i) . z + eps), with S = sum_j phi(k_j) v_j^T and "
        "z = sum_j phi(k_j) (Katharopoulos et al. 2020).",
        {
            {"embed_dim", "Feature width of the input; must match the incoming sequence"},
            {"num_heads", "Number of heads; embed_dim must divide evenly"},
            {"feature_map", "elu = elu(x) + 1 (the paper's choice, always positive); relu = max(x, 0)"},
            {"eps", "Added to each normaliser so a zero feature sum cannot divide by zero"},
            {"causal", "Each position attends to itself and earlier positions only"},
            {"use_bias", "Bias in the Q, K, V and output projections"}
        },
        {
            "Use it after an Embedding (+ Positional Encoding) where Multi-Head Attention would be too large",
            "Causal mode is computed as a masked length x length product: same result, quadratic cost",
            "Not identical to softmax attention: it is a different, cheaper model, not an approximation of it",
            "Code export does not support it yet; train it in Studio"
        },
        "Attention"
    };

    docs_[NodeType::TransformerEncoder] = {
        "Transformer Encoder",
        "One CPU-backed encoder block with self-attention and a feedforward network.",
        "Stack multiple nodes to create a deeper encoder. One node does not expand "
        "a num_layers setting internally.",
        {
            {"d_model", "Model dimension"},
            {"num_heads", "Number of attention heads"},
            {"dim_feedforward", "Feedforward hidden dimension"},
            {"dropout", "Dropout probability"},
            {"ffn_dropout", "Hidden FFN dropout after activation; default 0 preserves legacy behavior"},
            {"norm_first", "Apply normalization before attention and feedforward"}
        },
        {
            "d_model must divide evenly by num_heads",
            "dim_feedforward is commonly 4x d_model"
        },
        "Attention"
    };

    docs_[NodeType::TransformerDecoder] = {
        "Transformer Decoder",
        "One decoder-only Transformer block with masked self-attention, residual "
        "paths, normalization, and an internal feed-forward network. The feed-forward "
        "path is Dense(d_model -> dim_feedforward) -> activation -> Dense(dim_feedforward -> d_model), "
        "or a gated GLU-family network. Defaults are the original 2017 block; architecture_preset=llama_style "
        "sets norm_first=true, norm_type=rms_norm, ffn_type=gated, ffn_activation=silu (SwiGLU), ffn_bias=false, "
        "position_encoding=rope, attention_bias=false. qk_norm adds per-head query/key RMSNorm (OLMo 2, Gemma 3, Qwen3). "
        "Also: ALiBi positions, partial RoPE, parallel (GPT-J/PaLM) and sandwich (Gemma) layouts, grouped-query "
        "attention, sliding window, logit soft-cap and GPT-2 residual init scaling.",
        "Stack multiple nodes for depth. Internal attention projections and Dense/FC "
        "layers are owned by this composite node; edit dim_feedforward to change the "
        "hidden Dense width. Add another TransformerDecoder node to add a block. The Memory pin is reserved and fails "
        "closed when connected because cross-attention is not yet owned by the "
        "Studio runtime.",
        {
            {"d_model", "Model dimension"},
            {"num_heads", "Number of attention heads"},
            {"dim_feedforward", "Feedforward hidden dimension"},
            {"dropout", "Dropout probability"},
            {"ffn_dropout", "Hidden FFN dropout after activation; default 0 preserves legacy behavior"},
            {"norm_first", "Apply normalization before attention and feedforward (pre-norm)"},
            {"norm_type", "layer_norm or rms_norm (RMSNorm: scale only, no mean centring; LLaMA)"},
            {"norm_eps", "Epsilon inside the normalization square root (default 1e-5)"},
            {"ffn_type", "mlp, or gated: act(gate(x)) * up(x) then down; adds a third weight matrix"},
            {"architecture_preset", "custom, classic or llama_style; fills the block fields, editing one switches to custom"},
            {"ffn_activation", "relu, gelu (tanh approximation), gelu_exact (erf), silu/Swish, mish, elu, selu, leaky_relu, sigmoid, tanh, hardswish, squared_relu; gated+silu = SwiGLU, gated+gelu = GEGLU"},
            {"ffn_bias", "Learn biases in the feed-forward Dense layers (LLaMA turns this off)"},
            {"position_encoding", "external (Positional Encoding node) or rope (rotary embedding inside self-attention)"},
            {"rope_base", "Rotary frequency base, default 10000"},
            {"attention_bias", "Learn biases in the attention Q/K/V/output projections (LLaMA turns this off)"},
            {"qk_norm", "Per-head RMSNorm of queries and keys before the scores; stabilises training at higher learning rates"},
            {"rope_fraction", "Partial RoPE: fraction of head features rotated (GPT-NeoX 0.25)"},
            {"block_layout", "sequential, or parallel (GPT-J/PaLM: x + attn(n(x)) + ffn(n(x)); pre-norm only)"},
            {"sandwich_norm", "Gemma-style extra norm on each sub-layer output before the residual add (pre-norm only)"},
            {"num_kv_heads", "Grouped-query attention key/value heads; 0 = num_heads, 1 = multi-query"},
            {"sliding_window", "Mistral-style local causal window; 0 = full"},
            {"attn_logit_softcap", "Gemma 2 soft-cap on attention scores; 0 = off"},
            {"residual_init_scale", "Scales initial attention-output and FFN-down weights (GPT-2: 1/sqrt(2N))"}
        },
        {
            "d_model must divide evenly by num_heads",
            "Autoregressive generation loops remain a separate future contract",
            "position_encoding=rope/alibi, qk_norm, grouped-query attention and soft-capping run on the ArrayFire attention path (the CPU is ArrayFire's CPU backend)"
        },
        "Attention"
    };

    // Cyx Transformer Decoder (TOFIX124): the decoder block plus a loop.
    {
        NodeDocumentation cyx = docs_[NodeType::TransformerDecoder];
        cyx.title = "Cyx Transformer Decoder";
        cyx.description =
            "One Transformer Decoder block run Repeat times in a row with one set of weights (a looped, "
            "weight-tied block). Block: every Transformer Decoder setting; every pass runs the same block. "
            "Repeat: the number of passes; parameters stay one block's, compute, activations and the generation "
            "cache grow Repeat times. Step Signal: how the passes are told apart (none, as in ALBERT; "
            "step_embedding, a learned vector per pass, as in the Universal Transformer; input_injection, the "
            "input added again, as in Huginn). Looped transformers are published work (Universal Transformer, "
            "Huginn, Ouro, Mixture-of-Recursions). In the CyxBlock enwik8 test a loop beat "
            "separate blocks with the same parameters, lost to separate blocks with the same compute, and the "
            "step embedding helped.";
        cyx.usage =
            "Use it where parameters are the limit: Repeat 4 gives four passes for the weights of one block. "
            "Layouts: Transformer Decoder, Cyx Transformer Decoder, Transformer Decoder (untied entry and exit "
            "around the looped core, as Huginn and Mixture-of-Recursions), or several Cyx nodes in a row, each "
            "with its own weights. Repeat 1 is exactly a Transformer Decoder. For fewer passes, train with a "
            "lower Repeat: per-token exits were tested (CyxBlock A3) and a loop trained for fewer passes was as "
            "good, so they are not in this node. The Memory pin is rejected, as on Transformer Decoder.";
        cyx.parameters.insert(cyx.parameters.begin() + 3,
            {{"repeat", "Passes of the block with one set of weights, 1-64; 1 = a normal block"},
             {"step_signal", "none (shared weights, ALBERT); step_embedding (a learned vector added before each pass, Universal Transformer; Huginn reports it stops extrapolation to more passes); input_injection (the node's input added again before passes 2..N, Huginn). Needs repeat above 1"}});
        cyx.tips.push_back("Model Summary counts the multiply-adds of every pass; the parameter count is one block's (plus repeat x d_model for step_embedding)");
        docs_[NodeType::CyxTransformerDecoder] = std::move(cyx);
    }

    docs_[NodeType::PositionalEncoding] = {
        "Positional Encoding",
        "Adds deterministic sinusoidal position information to rank-3 embeddings.",
        "This node is CPU-backed, has no trainable parameters, and preserves the "
        "input shape. Add it before the first attention block.",
        {
            {"d_model", "Model dimension"},
            {"max_sequence_length", "Maximum supported sequence length"}
        },
        {
            "The input feature width must match d_model",
            "This implementation does not apply dropout"
        },
        "Attention"
    };

    // ===== Activation Functions =====
    docs_[NodeType::ReLU] = {
        "ReLU",
        "Rectified Linear Unit: f(x) = max(0, x). Simple, fast, and effective. "
        "The default choice for hidden layers.",
        "Can cause 'dying ReLU' if many neurons get stuck at 0.",
        {},
        {
            "Use as default activation",
            "Consider LeakyReLU if neurons are dying"
        },
        "Activation"
    };

    docs_[NodeType::LeakyReLU] = {
        "Leaky ReLU",
        "f(x) = x if x > 0, else alpha*x. Allows small gradients for negative values, "
        "preventing dying neurons.",
        "Typically alpha = 0.01.",
        {
            {"alpha", "Slope for negative values (default: 0.01)"}
        },
        {
            "Good default if ReLU causes dead neurons",
            "Often used in GANs"
        },
        "Activation"
    };

    docs_[NodeType::PReLU] = {
        "PReLU",
        "Parametric ReLU: LeakyReLU with learnable slope. "
        "The network learns the optimal negative slope.",
        "One parameter per channel or shared across all.",
        {},
        {
            "Slightly more parameters than LeakyReLU",
            "Can overfit on small datasets"
        },
        "Activation"
    };

    docs_[NodeType::ELU] = {
        "ELU",
        "Exponential Linear Unit: smooth version of ReLU for negative values. "
        "f(x) = x if x > 0, else alpha*(exp(x) - 1).",
        "Mean activations closer to zero, faster learning.",
        {
            {"alpha", "Scale for negative values (default: 1.0)"}
        },
        {
            "Better than ReLU for deep networks",
            "Slightly slower due to exponential"
        },
        "Activation"
    };

    docs_[NodeType::SELU] = {
        "SELU",
        "Scaled ELU with self-normalizing properties. "
        "Automatically keeps activations normalized through the network.",
        "Use with AlphaDropout, not standard Dropout.",
        {},
        {
            "Requires lecun_normal initialization",
            "Works best with fully-connected networks"
        },
        "Activation"
    };

    docs_[NodeType::GELU] = {
        "GELU",
        "Gaussian Error Linear Unit: smooth approximation of ReLU. "
        "The default activation in BERT, GPT, and modern Transformers.",
        "f(x) = x * Phi(x) where Phi is Gaussian CDF.",
        {},
        {
            "Standard for Transformer architectures",
            "Slightly better than ReLU for NLP"
        },
        "Activation"
    };

    docs_[NodeType::Swish] = {
        "Swish",
        "Self-gated activation: f(x) = x * sigmoid(x). "
        "Discovered by neural architecture search, often outperforms ReLU.",
        "Smooth, non-monotonic function.",
        {},
        {
            "Used in EfficientNet and modern CNNs",
            "Slightly more expensive than ReLU"
        },
        "Activation"
    };

    docs_[NodeType::ReLU6] = {
        "ReLU6",
        "f(x) = min(max(x, 0), 6): ReLU that stops rising at 6.",
        "Keeps activations in a small range, which suits low-precision and mobile networks.",
        {},
        {
            "MobileNetV1 and MobileNetV2 blocks (Conv2D -> BatchNorm -> ReLU6)",
            "A pretrained network whose weights were trained with ReLU6"
        },
        "Activation"
    };

    docs_[NodeType::Hardsigmoid] = {
        "Hardsigmoid",
        "f(x) = relu6(x + 3) / 6: a sigmoid made of straight pieces. 0 below -3, 1 above 3.",
        "Cheaper than Sigmoid, with nearly the same shape.",
        {},
        {
            "The gate of MobileNetV3's Squeeze-Excitation blocks",
            "A value between 0 and 1 where Sigmoid is too slow"
        },
        "Activation"
    };

    docs_[NodeType::Hardswish] = {
        "Hardswish",
        "f(x) = x * relu6(x + 3) / 6: Swish with its sigmoid replaced by a straight piece. "
        "0 below -3, x above 3.",
        "Cheaper than Swish and Mish, with nearly the same shape.",
        {},
        {
            "The activation of MobileNetV3 and EfficientNet-Lite",
            "A good swap for ReLU in small CNNs"
        },
        "Activation"
    };

    docs_[NodeType::Mish] = {
        "Mish",
        "f(x) = x * tanh(softplus(x)). Similar to Swish but smoother. "
        "Often slightly better than Swish in practice.",
        "More computationally expensive.",
        {},
        {
            "Try if Swish works well for your task",
            "Used in YOLOv4 and other vision models"
        },
        "Activation"
    };

    docs_[NodeType::Sigmoid] = {
        "Sigmoid",
        "f(x) = 1 / (1 + exp(-x)). Squashes input to (0, 1). "
        "Use for binary classification output or gates.",
        "Suffers from vanishing gradients in deep networks.",
        {},
        {
            "Right before BCE Loss (which takes probabilities)",
            "Right before BCE with Logits it is left out of the trained model: the loss applies it",
            "ReLU/GELU better for hidden layers"
        },
        "Activation"
    };

    docs_[NodeType::Tanh] = {
        "Tanh",
        "f(x) = (exp(x) - exp(-x)) / (exp(x) + exp(-x)). "
        "Squashes input to (-1, 1). Zero-centered unlike Sigmoid.",
        "Common in LSTM gates and some normalization contexts.",
        {},
        {
            "Better than Sigmoid for hidden layers",
            "Still has vanishing gradient issues"
        },
        "Activation"
    };

    docs_[NodeType::Softmax] = {
        "Softmax",
        "Converts logits to probabilities along the last dimension. "
        "For sequences, the probabilities sum to 1 at each step.",
        "softmax(x_i) = exp(x_i) / sum(exp(x_j)).",
        {},
        {
            "Right before Cross Entropy or Focal Loss it is left out of the trained model: the loss applies it",
            "Softmax then Tensor Log gives the log-probabilities NLL Loss takes",
            "Over one output it is always 1: use a Sigmoid for one output"
        },
        "Activation"
    };

    // ===== Shape Operations =====
    docs_[NodeType::Reshape] = {
        "Reshape",
        "Changes tensor dimensions without changing data. "
        "Total number of elements must remain the same.",
        "Use -1 for one dimension to infer automatically.",
        {
            {"shape", "Target shape tuple"}
        },
        {
            "Use to prepare data for different layer types",
            "-1 is useful when batch size varies"
        },
        "Shape Operations"
    };

    docs_[NodeType::Permute] = {
        "Permute",
        "Reorders tensor dimensions. Similar to numpy transpose but more general.",
        "Specify new order of dimensions.",
        {
            {"dims", "New dimension order (e.g., (0, 2, 1))"}
        },
        {
            "Common: (N,C,H,W) -> (N,H,W,C) for channels_last",
            "No data copy, just changes strides"
        },
        "Shape Operations"
    };

    docs_[NodeType::Squeeze] = {
        "Squeeze",
        "Removes dimensions of size 1. Cleans up extra dimensions.",
        "squeeze(dim) removes specific dim, squeeze() removes all size-1 dims.",
        {
            {"dim", "Dimension to squeeze (optional)"}
        },
        {
            "Useful after operations that add singleton dims",
            "Common after pooling to remove spatial dims"
        },
        "Shape Operations"
    };

    docs_[NodeType::Unsqueeze] = {
        "Unsqueeze",
        "Adds a dimension of size 1 at the specified position. "
        "Opposite of Squeeze.",
        "unsqueeze(0) adds batch dim, unsqueeze(-1) adds at end.",
        {
            {"dim", "Position to insert new dimension"}
        },
        {
            "Add batch dim: unsqueeze(0)",
            "Add channel dim: unsqueeze(1)"
        },
        "Shape Operations"
    };

    docs_[NodeType::View] = {
        "View",
        "Returns a new tensor with different shape but same data (PyTorch). "
        "Requires contiguous memory layout.",
        "Similar to Reshape but stricter about memory layout.",
        {
            {"shape", "Target shape"}
        },
        {
            "Call .contiguous() first if needed",
            "Slightly faster than Reshape when applicable"
        },
        "Shape Operations"
    };

    docs_[NodeType::Split] = {
        "Split",
        "Divides a tensor in two along a sample dimension.",
        "Output 1 takes the first split_size entries along dim and Output 2 the rest, "
        "like torch.split(x, [split_size, n - split_size], dim). Each output feeds its own "
        "branch; merge the branches again with Concatenate, Add, Multiply or Average.",
        {
            {"split_size", "Entries in Output 1 (at least 1, less than the dimension's size)"},
            {"dim", "Batched dimension to split: 1 = features, 3 = the channels of pictures, -1 = last; 0 (the batch) is refused"}
        },
        {
            "An unused output passes a zero gradient back",
            "Inverse of Concatenate on the same dim",
            "Among convolutions, dim 3 gives each branch some of the channels"
        },
        "Shape Operations"
    };

    // ===== Merge Operations =====
    docs_[NodeType::Concatenate] = {
        "Concatenate",
        "Joins multiple tensors along a dimension. "
        "All tensors must have same shape except in the concat dimension.",
        "Common for skip connections (DenseNet) and merging branches.",
        {
            {"dim", "Batched dimension to join on: 1 the features of rows, 2 the channels of a Conv1D's steps, 3 the channels of pictures, -1 the last"}
        },
        {
            "Use for DenseNet-style skip connections",
            "Increases channel count",
            "Conv1D branches: dim 1 after their global pools; dim 2 on their steps, the same for every row",
            "Conv2D branches: dim 3 puts their channels side by side, when their height and width agree"
        },
        "Merge Operations"
    };

    docs_[NodeType::Add] = {
        "Add",
        "Element-wise addition of multiple tensors. "
        "Inputs have one shape, or one rank where each axis that differs is 1 in one of them: "
        "that axis is repeated to meet the other, as PyTorch broadcasts.",
        "Standard for residual/skip connections (ResNet).",
        {},
        {
            "Use for ResNet-style skip connections",
            "Doesn't increase channel count",
            "A residual around a Conv1D: padding 'same', stride 1 and as many filters as its input has channels",
            "Add a speaker's [1, D] to every token of a [T, D] text: Unsqueeze gives [D] its size-1 axis"
        },
        "Merge Operations"
    };

    docs_[NodeType::Multiply] = {
        "Multiply",
        "Element-wise multiplication of tensors. "
        "Used for attention weights and gating mechanisms.",
        "Inputs have one shape, or one rank where each axis that differs is 1 in one of them "
        "(a [T, 1] gate scales every feature of its step), as PyTorch broadcasts.",
        {},
        {
            "Common in attention mechanisms",
            "Use for feature modulation"
        },
        "Merge Operations"
    };

    docs_[NodeType::Average] = {
        "Average",
        "Element-wise average of multiple tensors. "
        "Smoother than Add, useful for ensemble-like behavior.",
        "Inputs have one shape, or one rank where each axis that differs is 1 in one of them, "
        "as PyTorch broadcasts.",
        {},
        {
            "Use for model ensembling",
            "Less common than Add or Concatenate"
        },
        "Merge Operations"
    };

    // ===== Output =====
    docs_[NodeType::Output] = {
        "Output",
        "Marks the final output of the network. Connect the last layer here. "
        "Used for graph validation and code generation.",
        "Every valid graph must have at least one Output node.",
        {},
        {
            "Connect model output AND loss output",
            "Multiple outputs are supported"
        },
        "Output"
    };

    // ===== Loss Functions =====
    docs_[NodeType::MSELoss] = {
        "Mean Squared Error Loss",
        "Average of squared differences: mean((y_pred - y_true)^2). "
        "Standard loss for regression tasks. On images or audio the targets are the labels CSV's numbers, "
        "or the numbers that name the class folders (7, 21).",
        "Heavily penalizes large errors (outliers).",
        {},
        {
            "Use for regression (continuous outputs)",
            "Consider SmoothL1Loss if outliers are common"
        },
        "Loss Functions"
    };

    docs_[NodeType::CrossEntropyLoss] = {
        "Cross Entropy Loss",
        "Combines LogSoftmax and NLLLoss. Standard for multi-class classification. "
        "Input: raw logits (not softmaxed). Target: class indices.",
        "Numerically stable implementation.",
        {
            {"weight", "Class weights for imbalanced data"},
            {"label_smoothing", "Smooth labels to prevent overconfidence"},
            {"ignore_index", "Target id the loss skips (-100, as PyTorch). Padded tags and a language model's "
                             "positions without a next token hold it, and the token metrics leave it out; it "
                             "replaces an NER Sequence Builder's or Data Loader's own value"}
        },
        {
            "A Softmax right before it is left out of the trained model (the compile report says so)",
            "A Sigmoid before it trains worse and is warned",
            "Use class weights for imbalanced datasets"
        },
        "Loss Functions"
    };

    docs_[NodeType::BCELoss] = {
        "Binary Cross Entropy Loss",
        "Loss for binary classification. Input must be probabilities (after Sigmoid). "
        "-[y*log(p) + (1-y)*log(1-p)].",
        "Use BCEWithLogits for better numerical stability.",
        {},
        {
            "Input must be in (0,1): put a Sigmoid right before it; raw scores are refused",
            "Prefer BCEWithLogits in practice"
        },
        "Loss Functions"
    };

    docs_[NodeType::BCEWithLogits] = {
        "BCE with Logits Loss",
        "Binary cross entropy with built-in Sigmoid. More numerically stable than "
        "separate Sigmoid + BCELoss. The preferred choice for binary classification.",
        "Input: raw logits. Sigmoid is applied internally.",
        {
            {"pos_weight", "Weight for positive class (for imbalanced data)"},
            {"label_smoothing", "Trains on target x (1 - e) + e / 2 instead of hard 0 / 1 (0.1 is common)"}
        },
        {
            "Standard choice for binary classification",
            "A Sigmoid right before it is left out of the trained model (the loss applies it)",
            "Works well for multi-label classification too"
        },
        "Loss Functions"
    };

    docs_[NodeType::L1Loss] = {
        "L1 Loss (MAE)",
        "Mean Absolute Error: mean(|y_pred - y_true|). "
        "More robust to outliers than MSE.",
        "Linear penalty regardless of error magnitude.",
        {},
        {
            "Use when outliers are common",
            "Gradients don't diminish for large errors"
        },
        "Loss Functions"
    };

    docs_[NodeType::SmoothL1Loss] = {
        "Smooth L1 Loss (Huber)",
        "Combines L1 and L2: L2 for small errors, L1 for large errors. "
        "Best of both worlds for regression.",
        "Threshold 'beta' controls the switch point.",
        {
            {"beta", "Threshold for L1/L2 switch (default: 1.0)"}
        },
        {
            "Standard for bounding box regression (object detection)",
            "Good default for robust regression"
        },
        "Loss Functions"
    };

    docs_[NodeType::HuberLoss] = {
        "Huber Loss",
        "Same as Smooth L1 Loss. Quadratic for small errors, linear for large errors.",
        "Configurable threshold (delta).",
        {
            {"delta", "Threshold for quadratic/linear switch"}
        },
        {
            "Use when you want to limit influence of outliers",
            "Smooth transition between L2 and L1"
        },
        "Loss Functions"
    };

    docs_[NodeType::NLLLoss] = {
        "Negative Log Likelihood Loss",
        "Takes log-probabilities: Softmax then Tensor Log right before it. For multi-class classification. "
        "Usually prefer CrossEntropyLoss, the same maths on raw scores.",
        "Target: class indices (not one-hot).",
        {
            {"weight", "Class weights"},
            {"ignore_index", "Target id the loss skips (-100, as PyTorch). Padded tags hold it and the token "
                             "metrics leave it out; it replaces an NER Sequence Builder's or Data Loader's own value"}
        },
        {
            "Needs Softmax then Tensor Log right before it; anything else is refused",
            "CrossEntropyLoss is usually more convenient"
        },
        "Loss Functions"
    };

    docs_[NodeType::PreferencePairLoss] = {
        "Preference Loss (DPO)",
        "Preference tuning (DPO) for language models. Trains on token-window pairs from the Tokenizer's "
        "Rejected column: the chosen answer is scored against the rejected one, each relative to a frozen "
        "reference model.",
        "Computes -log sigmoid(beta * margin), margin = (log p_policy(chosen) - log p_reference(chosen)) - "
        "(log p_policy(rejected) - log p_reference(rejected)), each log p summed over the answer's tokens.",
        {
            {"beta", "How strongly the policy may move from the reference model (0.1 is usual)"},
            {"reference_checkpoint", "Checkpoint folder of the frozen reference model (the SFT model). Empty: "
                                     "the Data Loader's Initialize from checkpoint"},
            {"ignore_index", "Target id the loss skips (-100, as PyTorch). Padded targets and prompt positions "
                             "hold it, so only the answer's tokens count"}
        },
        {
            "Use after supervised fine-tuning, on prompts with a chosen and a rejected answer",
            "Takes raw token scores [N,T,C], as Cross Entropy does",
            "Start the run from the SFT checkpoint: by default it is also the reference model"
        },
        "Loss Functions"
    };

    docs_[NodeType::CoxLoss] = {
        "Cox Loss",
        "Time to event (also called survival analysis): for a table with a time column and an event column (1 = the "
        "event happened, 0 = censored, followed up to that time with no event yet). The model gives one log risk per "
        "row; rows whose event comes sooner should get a higher risk.",
        "Computes the negative Cox partial log-likelihood with Breslow ties, the mean over the batch's events: "
        "-(1/E) sum over events i of (eta_i - log sum over rows j with t_j >= t_i of exp(eta_j)).",
        {
            {"ties", "Breslow: every row still at risk at a tied time is in the risk set (lifelines, PyTorch reference)"},
            {"strata_column", "Optional. The C-index is scored inside each group of this column, then averaged; the "
                              "loss is unchanged"}
        },
        {
            "Set the Data Input's Label column to the time and its Event column to the event",
            "Risk sets are the batch: use large batches (the whole training set for a few thousand rows)",
            "The model's last layer has 1 unit and no activation",
            "The best epoch is the one with the highest validation C-index",
            "The loss reads times as 32-bit numbers: times within about 1 part in 16 million of each other count as "
            "tied (give long timestamps as durations from a start); the C-index reads them in 64-bit"
        },
        "Loss Functions"
    };

    docs_[NodeType::SISDRLoss] = {
        "SI-SDR Loss",
        "For a model that takes noise out of recordings: how far the clean sound stands above everything else in the "
        "prediction, in dB with a minus sign.",
        "With e the prediction, s the clean clip and a = <e, s> / |s|^2, a clip gives -10 log10(|a s|^2 / |e - a s|^2) "
        "over its own samples, and the loss is the mean over the clips. -12 means 12 dB. A louder or quieter "
        "prediction gives the same value.",
        {
            {"zero_mean", "Takes each clip's mean off both sounds first, for recordings with a constant offset"}
        },
        {
            "Prediction: the Apply Mask's output. Targets: the wire that feeds the Audio Augmentation",
            "It does not hear the level: add a Multi-Resolution STFT Loss at a weight of about 0.5",
            "The run is judged by the SI-SDR gain: how much closer to the clean clip the sound is after the model",
            "A silent clean clip counts 0"
        },
        "Loss Functions"
    };

    docs_[NodeType::MultiResolutionStftLoss] = {
        "Multi-Resolution STFT Loss",
        "How far the spectrograms of the prediction and the clean sound are apart, at three window lengths at once.",
        "At each resolution, with S and E the magnitudes of the clean clip and the prediction: |S - E| / |S| (the root "
        "of the sum of squares) plus the mean of |log S - log E|, each times its weight. A clip gives the mean over the "
        "three resolutions, over its own samples, and the loss is the mean over the clips.",
        {
            {"convergence_weight", "How much the shape of the spectrum counts; 0 leaves it out"},
            {"magnitude_weight", "How much the log magnitudes count; 0 leaves them out"},
            {"short_window_ms, short_hop_ms", "The short resolution: when a sound happens"},
            {"middle_window_ms, middle_hop_ms", "The middle one: what speech recognisers use"},
            {"long_window_ms, long_hop_ms", "The long one: which notes a sound holds"}
        },
        {
            "Use it beside an SI-SDR Loss, which does not hear the level",
            "Windows and hops are in milliseconds, so they fit any sample rate",
            "Clips must be longer than half of the longest FFT (32 ms with the defaults at 16000 Hz)"
        },
        "Loss Functions"
    };

    docs_[NodeType::AngularMarginLoss] = {
        "Angular Margin Loss",
        "Cross entropy where the right class has to win by an angle, not just win. It pulls one class's rows "
        "together and pushes classes apart, so the layer before the Cosine Dense also tells apart people, faces or "
        "products the model never saw.",
        "Cross entropy with scale x cos(angle + margin) for the right class and scale x cos(angle) for the others "
        "(ArcFace, AAM-Softmax). The scale is the Cosine Dense's.",
        {
            {"margin", "The angle to win by, in radians (0.2 = 11 degrees, usual for voices)"},
            {"grow_epochs", "The epoch the margin has grown to its value by, from 0 in the first"}
        },
        {
            "Takes a Cosine Dense only",
            "Validation always reads the whole margin; a resumed run goes on at its own epoch",
            "Judge the run by a Pair Metrics node's equal error rate, with the Data Split's parts made of whole classes"
        },
        "Loss Functions"
    };

    docs_[NodeType::MatchingPairsLoss] = {
        "Matching Pairs Loss",
        "Teaches two encoders which rows belong together: each row of one side has to find its own row of the other "
        "side among the rows of its batch.",
        "Softmax form: the mean of two cross entropies over scale x cosine, A to B and B to A (CLIP). Sigmoid form: "
        "each pair on its own, matching or not (SigLIP). Rows with the same text are left out of each other's wrong "
        "answers.",
        {},
        {
            "Takes a Paired Embeddings only, and its form from there",
            "Wire the Data Loader's text to Same item",
            "A larger batch is a harder and better task; its memory grows with the square of the batch",
            "It trains alone: a graph with this loss has no other",
            "The run is judged by its mean recall over the whole Validation part, not by an accuracy; the best epoch and "
            "early stopping follow it",
            "Read a recall beside the number of rows and what luck gives: recall@10 of 20 rows is 50 % by luck"
        },
        "Loss Functions"
    };

    docs_[NodeType::SoftDiceLoss] = {
        "Soft Dice Loss",
        "Dice overlap loss for segmentation-style probability masks. "
        "Predictions and targets must be same-shaped Float32 tensors.",
        "Computes 1 - Dice coefficient with a smoothing constant.",
        {
            {"smooth", "Smoothing constant to avoid division by zero"}
        },
        {
            "Use with probability masks, not raw logits",
            "Targets must match prediction shape"
        },
        "Loss Functions"
    };

    docs_[NodeType::TverskyLoss] = {
        "Tversky Loss",
        "Tversky overlap loss for imbalanced segmentation-style probability masks. "
        "Predictions and targets must be same-shaped Float32 tensors.",
        "Computes 1 - (TP + smooth) / (TP + alpha*FP + beta*FN + smooth).",
        {
            {"alpha", "False-positive penalty"},
            {"beta", "False-negative penalty"},
            {"smooth", "Smoothing constant to avoid division by zero"}
        },
        {
            "Use with probability masks, not raw logits",
            "Targets must match prediction shape",
            "Increase beta when false negatives are more costly"
        },
        "Loss Functions"
    };

    docs_[NodeType::JaccardLoss] = {
        "Jaccard / IoU Loss",
        "Intersection-over-union loss for segmentation-style probability masks. "
        "Predictions and targets must be same-shaped Float32 tensors.",
        "Computes 1 - (intersection + smooth) / (union + smooth).",
        {
            {"smooth", "Smoothing constant to avoid division by zero"}
        },
        {
            "Use with probability masks, not raw logits",
            "Targets must match prediction shape",
            "Equivalent to optimizing soft IoU overlap"
        },
        "Loss Functions"
    };

    // ===== Optimizers =====
    docs_[NodeType::SGD] = {
        "Stochastic Gradient Descent",
        "Classic optimizer. Simple but requires careful learning rate tuning. "
        "Add momentum for faster convergence.",
        "g = gradient + weight_decay * weight; v = momentum * v + g; weight = weight - lr * v "
        "(with Nesterov: lr * (g + momentum * v)). torch.optim.SGD, dampening 0.",
        {
            {"learning_rate", "Positive update step size (0.01 default)"},
            {"momentum", "Momentum coefficient in [0, 1)"},
            {"nesterov", "Look-ahead momentum; needs momentum above 0"},
            {"weight_decay", "L2 decay added to the gradient; 0 = off"},
            {"weight_decay_exclude", "none, or norms_and_biases (1-D tensors skip the decay); a Paired Embeddings' learned scale "
                                     "and bias never decay"}
        },
        {
            "Use momentum >= 0.9 for better convergence",
            "May generalize better than Adam for some tasks"
        },
        "Optimizers"
    };

    docs_[NodeType::Adam] = {
        "Adam Optimizer",
        "Adaptive learning rates per parameter. Combines momentum and RMSprop. "
        "Good default choice that works well for most tasks.",
        "Tracks running mean and variance of gradients.",
        {
            {"learning_rate", "Positive update step size (0.001 default)"},
            {"beta1", "First-moment decay coefficient"},
            {"beta2", "Second-moment decay coefficient"},
            {"epsilon", "Positive numerical-stability constant"}
        },
        {
            "Default choice for most deep learning",
            "lr=3e-4 is a common starting point"
        },
        "Optimizers"
    };

    docs_[NodeType::AdamW] = {
        "AdamW Optimizer",
        "Adam with decoupled weight decay. Fixes L2 regularization in Adam. "
        "Better generalization than standard Adam.",
        "Weight decay applied directly to weights, not to gradient.",
        {
            {"learning_rate", "Positive update step size"},
            {"beta1", "First-moment decay coefficient"},
            {"beta2", "Second-moment decay coefficient"},
            {"epsilon", "Positive numerical-stability constant"},
            {"weight_decay", "Weight decay coefficient (0.01 typical); a Paired Embeddings' learned scale and bias never "
                             "decay"}
        },
        {
            "Preferred over Adam when using weight decay",
            "Common in Transformer training stacks"
        },
        "Optimizers"
    };

    docs_[NodeType::RMSprop] = {
        "RMSprop Optimizer",
        "Adaptive learning rate based on recent gradient magnitudes. "
        "Good for non-stationary objectives and RNNs.",
        "Divides learning rate by running average of recent gradient magnitudes.",
        {
            {"learning_rate", "Positive update step size (0.001 default)"},
            {"alpha", "Smoothing constant (0.99)"},
            {"epsilon", "Positive numerical-stability constant"},
            {"momentum", "Momentum coefficient in [0, 1)"}
        },
        {
            "Often works well for RNNs",
            "Predecessor to Adam"
        },
        "Optimizers"
    };

    docs_[NodeType::Adagrad] = {
        "Adagrad Optimizer",
        "Adapts learning rate per parameter based on historical gradients. "
        "Good for sparse data but learning rate decays aggressively.",
        "Parameters with large gradients get smaller updates.",
        {
            {"learning_rate", "Positive initial update step size"},
            {"epsilon", "Positive numerical-stability constant"}
        },
        {
            "Good for sparse features (NLP, recommender systems)",
            "Learning rate may decay too fast for deep learning"
        },
        "Optimizers"
    };

    docs_[NodeType::NAdam] = {
        "NAdam Optimizer",
        "Adam with Nesterov momentum. Looks ahead in gradient direction. "
        "Often slightly faster convergence than Adam.",
        "Combines Adam's adaptivity with Nesterov's look-ahead.",
        {
            {"learning_rate", "Positive update step size"},
            {"beta1", "First-moment decay coefficient"},
            {"beta2", "Second-moment decay coefficient"},
            {"epsilon", "Positive numerical-stability constant"}
        },
        {
            "Try if Adam is working well",
            "May converge faster in some cases"
        },
        "Optimizers"
    };

    // Keep compact tooltips and the help panel aligned with each optimizer's settings.
    auto& registry = cyxwiz::NodeMetadataRegistry::Instance();
    registry.Initialize();
    for (const auto* metadata : registry.GetByCategory(cyxwiz::NodeCategory::Training)) {
        if (!cyxwiz::IsSupportedOptimizerNodeType(metadata->type) || docs_.count(metadata->type)) continue;
        auto& doc = docs_[metadata->type];
        doc.title = metadata->name + " Optimizer";
        doc.category = "Optimizers";
        doc.description = metadata->brief_description;
        doc.usage = "Connect Loss inputs and optionally link the State output to a learning-rate scheduler.";
        for (const auto& param : metadata->parameters) {
            doc.parameters.emplace_back(param.name, param.description);
        }
    }

    // ===== LR Schedulers =====
    docs_[NodeType::StepLR] = {
        "Step LR",
        "Multiplies the learning rate by gamma every step_size epochs. Connect the optimizer's "
        "State output to its Optimizer input.",
        "lr = learning_rate * gamma^floor(epoch / step_size), set after each completed epoch "
        "(torch.optim.lr_scheduler.StepLR).",
        {
            {"step_size", "Epochs between decays"},
            {"gamma", "Factor applied at each decay (0.1 is common)"}
        },
        {
            "Common: decay by 0.1 every 30 epochs",
            "One scheduler per optimizer; not together with the optimizer's lr_schedule",
            "Resuming a run continues the schedule from the checkpoint"
        },
        "LR Schedulers"
    };

    docs_[NodeType::CosineAnnealing] = {
        "Cosine LR",
        "Anneals the learning rate along a cosine from learning_rate down to eta_min over T_max epochs.",
        "lr = eta_min + (learning_rate - eta_min) * (1 + cos(pi * epoch / T_max)) / 2, set after each "
        "completed epoch (torch.optim.lr_scheduler.CosineAnnealingLR).",
        {
            {"T_max", "Epochs from learning_rate down to eta_min (usually the epoch count)"},
            {"eta_min", "Lowest learning rate"}
        },
        {
            "Set T_max to the run's epochs to end at eta_min",
            "Past T_max the cosine rises again, as in PyTorch"
        },
        "LR Schedulers"
    };

    docs_[NodeType::ReduceOnPlateau] = {
        "Reduce LR",
        "Cuts the learning rate by factor when the validation loss has not improved for patience "
        "validated epochs. Needs validation data (Data Split val_ratio above 0, or a Dev dataset).",
        "After each epoch that ran validation: if the loss is not below best - threshold for more than "
        "patience epochs, lr = max(lr * factor, min_lr) (torch ReduceLROnPlateau, mode='min', "
        "threshold_mode='abs', cooldown=0).",
        {
            {"factor", "Factor applied when the loss plateaus"},
            {"patience", "Validated epochs without improvement before a cut"},
            {"threshold", "Smallest loss decrease that counts as improvement (absolute)"},
            {"min_lr", "Learning rate floor"}
        },
        {
            "With validation_freq above 1 it steps only on validated epochs",
            "Good when the right schedule is unknown"
        },
        "LR Schedulers"
    };

    docs_[NodeType::ExponentialLR] = {
        "Exponential LR",
        "Multiplies the learning rate by gamma after every epoch.",
        "lr = learning_rate * gamma^epoch, set after each completed epoch "
        "(torch.optim.lr_scheduler.ExponentialLR).",
        {
            {"gamma", "Factor applied after each epoch (e.g. 0.95)"}
        },
        {
            "Decays fast: keep gamma close to 1"
        },
        "LR Schedulers"
    };

    docs_[NodeType::WarmupScheduler] = {
        "Warmup LR",
        "Ramps the learning rate up linearly from start_factor * learning_rate to learning_rate over "
        "warmup_epochs, then holds it.",
        "lr = learning_rate * (start_factor + (1 - start_factor) * min(epoch / warmup_epochs, 1)), set "
        "after each completed epoch (torch LinearLR, end_factor=1.0, total_iters=warmup_epochs).",
        {
            {"warmup_epochs", "Epochs to reach learning_rate"},
            {"start_factor", "First epoch's rate as a fraction of learning_rate (above 0, at most 1)"}
        },
        {
            "Per-update warmup with a decay after it: use the optimizer's lr_schedule instead"
        },
        "LR Schedulers"
    };

    // ===== Regularization Nodes =====
    docs_[NodeType::L1Regularization] = {
        "L1 Regularization (Lasso)",
        "Adds lambda x the sum of absolute parameter values to the training loss. Pushes weights "
        "towards exactly zero. Wire it between the loss and the optimizer: Loss -> L1 -> Optimizer.",
        "loss = loss + lambda * sum(|w|) over every trainable parameter (weights and biases; a Paired Embeddings' "
        "learned scale and bias are left out); the gradient lambda * sign(w) joins every optimizer step before gradient clipping, as PyTorch's "
        "loss + lam * sum(p.abs().sum() for p in model.parameters()).",
        {
            {"lambda", "Penalty strength (0 or above)"}
        },
        {
            "One regularization node per loss; Elastic Net combines L1 and L2",
            "The reported training loss is the data loss without the penalty"
        },
        "Regularization"
    };

    docs_[NodeType::L2Regularization] = {
        "L2 Regularization (Ridge)",
        "Adds lambda x the sum of squared parameter values to the training loss. Keeps weights small. "
        "Wire it between the loss and the optimizer: Loss -> L2 -> Optimizer.",
        "loss = loss + lambda * sum(w^2) over every trainable parameter (weights and biases; a Paired Embeddings' "
        "learned scale and bias are left out); the gradient 2 * lambda * w joins every optimizer step before gradient clipping.",
        {
            {"lambda", "Penalty strength (0 or above)"}
        },
        {
            "With SGD this equals weight_decay = 2 * lambda; with Adam it is not the same, and AdamW's "
            "weight_decay is decoupled from the loss",
            "The reported training loss is the data loss without the penalty"
        },
        "Regularization"
    };

    docs_[NodeType::ElasticNet] = {
        "Elastic Net Regularization",
        "Adds a mix of the L1 and L2 penalties to the training loss. Wire it between the loss and the "
        "optimizer: Loss -> Elastic Net -> Optimizer.",
        "loss = loss + lambda * (l1_ratio * sum(|w|) + (1 - l1_ratio) * sum(w^2)) over every trainable "
        "parameter but a Paired Embeddings' learned scale and bias. l1_ratio 1 is L1 Regularization, 0 is L2 Regularization.",
        {
            {"lambda", "Penalty strength (0 or above)"},
            {"l1_ratio", "Share of the L1 term, 0 to 1"}
        },
        {
            "l1_ratio 0.5 weighs both terms equally",
            "The reported training loss is the data loss without the penalty"
        },
        "Regularization"
    };

    // ===== Utility Nodes =====
    docs_[NodeType::Lambda] = {
        "Lambda Layer",
        "Wraps an arbitrary function as a layer. For custom operations "
        "not covered by standard layers.",
        "Define any tensor transformation.",
        {
            {"function", "Python lambda or function name"}
        },
        {
            "Use for simple custom ops",
            "Consider custom Layer class for complex logic"
        },
        "Utility"
    };

    docs_[NodeType::Identity] = {
        "Identity",
        "Passes input through unchanged. Useful as a placeholder "
        "or for conditional bypass.",
        "Output equals input exactly.",
        {},
        {
            "Use in conditional architectures",
            "Helpful during model development"
        },
        "Utility"
    };

    docs_[NodeType::Constant] = {
        "Constant",
        "Outputs a fixed constant value. Used for fixed biases "
        "or reference values.",
        "Not trainable.",
        {
            {"value", "The constant value or tensor"}
        },
        {
            "Use for fixed parameters",
            "Consider Parameter node for trainable version"
        },
        "Utility"
    };

    docs_[NodeType::Parameter] = {
        "Parameter",
        "A trainable parameter tensor. Can be initialized and updated "
        "during training like layer weights.",
        "Registered as model parameter.",
        {
            {"shape", "Shape of the parameter tensor"},
            {"init", "Initialization method"}
        },
        {
            "Use for learnable embeddings or scaling factors",
            "Will be updated by optimizer"
        },
        "Utility"
    };

    // ===== Data Pipeline Nodes =====
    docs_[NodeType::DataLoader] = {
        "Data Loader",
        "Gives the model its batches: a pin for each column it uses, with the type of data the column holds. "
        "Train updates weights; Validation and Test are read by the run's own checks.",
        "Takes the Partitions of a Data Split and gives a pin for each column in use. What a pin is for is said by "
        "its wire: into the model, or to the loss's Targets.",
        {
            {"pins", "The columns the model reads, each with its name, its type, how shorter rows are filled and where "
                     "longer ones are cut. Saved as a list: a wire stays on its pin when the list changes"},
            {"batch_size", "Samples per batch"},
            {"shuffle", "Randomize training order each epoch (a table on disk mixes several row groups)"},
            {"drop_last", "Drop incomplete final training batch"},
            {"similar_lengths", "Rows of about one length share a batch, so less of it is filler"},
            {"rows_to_use", "All Train rows, a share for a quick try, or one batch to see that the model can learn at all"},
            {"stop_after_steps", "End the run after so many steps, or minutes (stop_after_minutes)"}
        },
        {
            "See a batch, in its dialog, shows the rows a run would read, with their texts, pictures and sounds",
            "Match to the data again says what it would change before it does it, and never removes a wired pin",
            "Shuffle and balancing apply to Train only",
            "Validation and Test come from the Data Split, not from branches of their own on the canvas"
        },
        "Data Pipeline"
    };

    docs_[NodeType::DataSplit] = {
        "Data Split",
        "Resolves train, validation, and test partition policy for a dataset. "
        "Runtime batchers consume the compiler-resolved partitions.",
        "New nodes expose Dataset role inputs and one partition output. Older "
        "saved graphs may still show Train/Val/Test tensor pins as legacy "
        "compatibility pins, not separate model-branch execution paths.",
        {
            {"train_ratio", "Fraction for training when a role is derived (e.g., 0.8)"},
            {"val_ratio", "Fraction for validation when derived from Train (e.g., 0.1)"},
            {"test_ratio", "Fraction for test when derived from Train (e.g., 0.1)"},
            {"parts_of", "Rows, or whole classes: a class in one part only, so Validation and Test are about classes "
                         "the model never saw. A Pair Metrics node over every pair then judges the run"},
            {"stratified", "Preserve class distribution when labels allow (not for text sequences); with a regression loss, each quantile bin of the target"},
            {"shuffle", "Shuffle the rows before splitting them (seeded); off cuts them in file order. "
                        "Time series are always cut in time order"},
            {"seed", "Deterministic split seed"},
            {"label_column", "Label column when a step before the split makes or renames it; empty uses the Data Input's"}
        },
        {
            "The Data Loader's Shuffle orders the batches; it does not change which rows are in each part",
            "A label is never guessed from a column's name: a graph with a loss needs a Label column here or on the Data Input",
            "Class labels (a loss that reads classes) are read from the Train rows: whole numbers 0 to K-1 (K: the model's class outputs) as they are; other whole numbers (1..3, -1 / +1) numbered in number order; texts in sorted order (all-number texts as numbers: 1, 2, 10). A fraction, more different values than the K outputs, or a Validation / Test class the Train rows lack stops the run, naming the column, value and rows",
            "External Dev/Test sources are preserved by role resolution",
            "Do not build separate Val/Test model branches from legacy pins"
        },
        "Data Pipeline"
    };

    docs_[NodeType::Normalize] = {
        "Normalize",
        "Centres and scales the inputs: output = (input - mean) / std.",
        "Statistics: from the training rows (tables and images: measured at the start of every run on the Train "
        "part only, one value, one per image channel or one per table column, kept with the model; not for "
        "audio), same for every "
        "channel (one mean and std: tables, audio, images), per bin (audio features: one "
        "mean and std per feature row, fitted on the Train clips' real frames and kept with the model), per clip "
        "(audio features: each clip by its own real frames), per channel (one for each image channel, applied each "
        "batch on the GPU after the image steps) or ImageNet (torchvision's values). On audio features the padding "
        "after a clip's own frames is 0 afterwards. Same result in training, validation and test.",
        {
            {"statistics", "training, same, per_bin, per_clip, per_channel or imagenet"},
            {"per", "From the training rows: one value, one pair for each image channel, or one pair for each table "
                    "column (a constant column divided by 1, as scikit-learn's StandardScaler)"},
            {"mean, std", "Same for every channel: the one mean and std"},
            {"channel_mean, channel_std", "Per channel: one value for each image channel (R, G, B, or grey)"}
        },
        {
            "Tables and images: From the training rows needs nothing typed and never sees the validation or test "
            "rows",
            "Tables whose columns have different units (0/1 flags beside counts in the thousands): Per: Each column "
            "(a new Normalize on a table starts there); with One value the run start and Compile note columns "
            "whose spreads differ more than 100 times",
            "Columns that share one range (16 or more, all whole numbers 0 to 255 or all within 0..1, such as an "
            "image kept as a table): Per: One value (a new Normalize there stays at it); Each column would turn a "
            "rare value in a column that is almost always the same into a very large one. An id column without a "
            "role makes the table mixed: give it a role",
            "Audio: Per bin after a Mel Spectrogram, Spectrogram or MFCC (a new Normalize on an audio graph starts "
            "there); Per clip keeps the scaling the loader once did without a node",
            "ImageNet statistics for models pretrained on ImageNet",
            "Your data's own: Data Studio > Explore > Profile > Channel statistics > Use in Normalize"
        },
        "Data Pipeline"
    };

    // Image transforms (TOFIX140): between Resize and Normalize, run by the
    // image batcher on the ArrayFire device; torchvision semantics.
    docs_[NodeType::CenterCrop] = {
        "Center Crop",
        "Keeps the middle height x width of every image (torchvision CenterCrop).",
        "Runs in training, validation and test. The model's input becomes [height, width, C].",
        {
            {"width", "Crop width in pixels, at most the image width"},
            {"height", "Crop height in pixels, at most the image height"}
        },
        {
            "Classic pipeline: Resize 256 -> Center Crop 224",
            "Place between Resize and Normalize"
        },
        "Data Pipeline"
    };

    docs_[NodeType::RandomCrop] = {
        "Random Crop",
        "Crops each training image at its own random position (torchvision RandomCrop).",
        "Validation and test take the centre crop of the same size, so the input shape stays "
        "[height, width, C] in every phase.",
        {
            {"width", "Crop width in pixels, at most the padded image width"},
            {"height", "Crop height in pixels, at most the padded image height"},
            {"padding", "Zero border added on every side first (0 = none)"}
        },
        {
            "Resize a little larger than the crop (e.g. 72 -> 64) so crops differ",
            "CIFAR recipe: Random Crop 32 with padding 4 on 32 x 32 images",
            "Teaches the model that position does not decide the class"
        },
        "Data Pipeline"
    };

    docs_[NodeType::HorizontalFlip] = {
        "Horizontal Flip",
        "Mirrors training images left to right with the given probability (torchvision RandomHorizontalFlip).",
        "Validation and test images pass through unchanged.",
        {
            {"probability", "Chance that a training image is flipped (0 to 1)"}
        },
        {
            "Safe for most photos; avoid for text or digits where left and right differ",
        },
        "Data Pipeline"
    };

    docs_[NodeType::VerticalFlip] = {
        "Vertical Flip",
        "Flips training images top to bottom with the given probability (torchvision RandomVerticalFlip).",
        "Validation and test images pass through unchanged.",
        {
            {"probability", "Chance that a training image is flipped (0 to 1)"}
        },
        {
            "For images with no natural up: satellite, microscopy, textures",
        },
        "Data Pipeline"
    };

    docs_[NodeType::ImageRotate] = {
        "Image Rotate",
        "Rotates training images about their centre by a random angle (torchvision RandomRotation).",
        "With the given probability the angle is drawn from [-max_angle, max_angle] degrees; the size "
        "stays the same and corners outside the image become 0. Validation and test pass through.",
        {
            {"max_angle", "Largest rotation in degrees, either way (0 to 180)"},
            {"probability", "Chance that a training image is rotated (0 to 1)"},
            {"interpolation", "nearest (torchvision's default) or bilinear"}
        },
        {
            "Small angles (10-20 degrees) suit photos; large ones suit rotation-free subjects",
        },
        "Data Pipeline"
    };

    docs_[NodeType::ColorJitter] = {
        "Color Jitter",
        "Varies brightness, contrast, saturation and hue of each training image (torchvision ColorJitter).",
        "Each image gets its own factors, applied in a random order: brightness, contrast and "
        "saturation from [max(0, 1 - v), 1 + v], hue shifted by [-hue, hue]. Validation and test pass through.",
        {
            {"brightness", "Brightness spread (0 turns it off)"},
            {"contrast", "Contrast spread (0 turns it off)"},
            {"saturation", "Saturation spread (0 turns it off; no effect on one channel)"},
            {"hue", "Hue shift, 0 to 0.5 (0 turns it off; no effect on one channel)"}
        },
        {
            "Helps models that must cope with different lighting and cameras",
        },
        "Data Pipeline"
    };

    docs_[NodeType::RandomResizedCrop] = {
        "Random Resized Crop",
        "Crops a random box of each training image and resizes it (torchvision RandomResizedCrop).",
        "The box covers scale_min to scale_max of the image with an aspect ratio (width / height) from "
        "ratio_min to ratio_max; it is resized to width x height (bilinear antialiased, or nearest). "
        "Validation and test take the centred box. 0 keeps the incoming size.",
        {
            {"width / height", "Output size in pixels; 0 keeps the incoming size"},
            {"scale_min / scale_max", "Box area as a fraction of the image (torchvision: 0.08 to 1)"},
            {"ratio_min / ratio_max", "Box aspect ratio, width / height (torchvision: 3/4 to 4/3)"},
            {"interpolation", "bilinear (antialiased, torchvision's default) or nearest"}
        },
        {
            "The ImageNet training recipe: Random Resized Crop 224 -> Horizontal Flip",
        },
        "Data Pipeline"
    };

    docs_[NodeType::RandomAffine] = {
        "Random Affine",
        "Rotates, shifts, scales and shears each training image at random (torchvision RandomAffine).",
        "Angle from [-degrees, degrees], shift up to translate_x / translate_y of the side in whole pixels, "
        "scale from scale_min to scale_max, shears from their ranges, all about the centre; pixels from "
        "outside the image take fill. Validation and test pass through.",
        {
            {"degrees", "Largest rotation, either way (0 to 180)"},
            {"translate_x / translate_y", "Largest shift as a fraction of the width / height"},
            {"scale_min / scale_max", "Scale factor range (1 and 1 = no scaling)"},
            {"shear_x / shear_y min and max", "Shear ranges in degrees (0 and 0 = none)"},
            {"interpolation", "nearest (torchvision's default) or bilinear"},
            {"fill", "Value of the pixels from outside the image, 0 to 1"}
        },
        {
            "Keeps one random geometry step instead of Image Rotate plus a crop",
        },
        "Data Pipeline"
    };

    docs_[NodeType::RandomPerspective] = {
        "Random Perspective",
        "Tilts training images as if seen from another angle (torchvision RandomPerspective).",
        "With the given probability each corner moves inwards by up to distortion of half the side; "
        "pixels from outside the image take fill. Validation and test pass through.",
        {
            {"distortion", "How far the corners may move, 0 to 1"},
            {"probability", "Chance that a training image is tilted"},
            {"interpolation", "bilinear (torchvision's default) or nearest"},
            {"fill", "Value of the pixels from outside the image, 0 to 1"}
        },
        {
            "Suits photos of flat things (documents, signs) taken at an angle",
        },
        "Data Pipeline"
    };

    docs_[NodeType::RandomGrayscale] = {
        "Random Grayscale",
        "Turns some training images gray, keeping their channels (torchvision RandomGrayscale).",
        "With the given probability a training image becomes its luminance in every channel, so the "
        "model's input shape does not change. Validation and test pass through.",
        {
            {"probability", "Chance that a training image turns gray (torchvision: 0.1)"}
        },
        {
            "Makes a model rely less on colour",
        },
        "Data Pipeline"
    };

    docs_[NodeType::GaussianNoise] = {
        "Gaussian Noise",
        "Adds random noise to every pixel of training images (torchvision v2 GaussianNoise).",
        "Noise from N(mean, sigma) on pixels in [0, 1], drawn on the device for every batch; clip keeps "
        "the result in [0, 1]. Validation and test pass through.",
        {
            {"mean", "Mean of the noise"},
            {"sigma", "Standard deviation of the noise (torchvision: 0.1)"},
            {"clip", "Keep the result in [0, 1]"}
        },
        {
            "Helps models that must cope with noisy sensors or low light",
        },
        "Data Pipeline"
    };

    docs_[NodeType::ImageGaussianBlur] = {
        "Image Gaussian Blur",
        "Smooths every image with a Gaussian kernel, edges reflected (torchvision gaussian_blur).",
        "Runs in training, validation and test; the shape stays the same.",
        {
            {"kernel_size", "Odd kernel width; kernel_size / 2 must be below both image sides"},
            {"sigma", "Gaussian standard deviation in pixels"}
        },
        {
            "Removes fine noise; large kernels also remove detail the model may need",
        },
        "Data Pipeline"
    };

    docs_[NodeType::Grayscale] = {
        "Grayscale",
        "Turns every image into one luminance channel: 0.2989 R + 0.587 G + 0.114 B (torchvision Grayscale).",
        "Runs in training, validation and test. The model's input becomes [H, W, 1].",
        {},
        {
            "A third of the input size when colour does not matter",
        },
        "Data Pipeline"
    };

    docs_[NodeType::MorphologyTransform] = {
        "Morphology Transform",
        "Grey-level erosion, dilation, opening, closing and their differences with a flat square kernel.",
        "Pixels outside the image are ignored (kornia.morphology). Runs in training, validation and test.",
        {
            {"operation", "erode, dilate, open, close, gradient, tophat or blackhat"},
            {"kernel_size", "Odd width of the square kernel"}
        },
        {
            "open removes small bright specks; close fills small dark holes",
            "gradient outlines shapes; tophat keeps small bright details"
        },
        "Data Pipeline"
    };

    docs_[NodeType::ImageContrast] = {
        "Image Contrast (CLAHE)",
        "Evens out contrast in every image, tile by tile (OpenCV CLAHE); colour images change only their lightness.",
        "Done once when the images are prepared (OpenCV, CPU), in canvas order before the first random step. "
        "Runs in training, validation and test.",
        {
            {"clip_limit", "How far contrast may be raised; 1 is almost none"},
            {"tile_grid", "Tiles per side; each tile gets its own histogram"},
            {"colour", "lightness (Lab L, colours stay) or each_channel"}
        },
        {
            "Dark or washed-out photos: details in shadows and highlights show",
            "X-rays and scans: the usual first step",
        },
        "Data Pipeline"
    };

    docs_[NodeType::ImageDenoise] = {
        "Image Denoise",
        "Removes grain while keeping edges (OpenCV non-local means). Slow, so done once.",
        "Done once when the images are prepared (OpenCV, CPU), in canvas order before the first random step. "
        "Runs in training, validation and test.",
        {
            {"strength", "Lightness filter strength; higher removes more noise and detail"},
            {"colour_strength", "Colour filter strength"},
            {"patch_size", "Odd patch width compared between pixels"},
            {"search_size", "Odd width of the window searched for similar patches"}
        },
        {
            "Noisy camera or low-light images",
            "About 45 ms an image at 64 x 64: preparing takes minutes, once",
        },
        "Data Pipeline"
    };

    docs_[NodeType::ImageSharpen] = {
        "Image Sharpen",
        "Unsharp mask: adds back the detail a Gaussian blur of the given radius removes.",
        "Done once when the images are prepared (OpenCV, CPU), in canvas order before the first random step. "
        "Runs in training, validation and test.",
        {
            {"amount", "How much detail is added back"},
            {"radius", "Blur sigma in pixels"},
            {"threshold", "Detail below this (0 to 1) is left alone"}
        },
        {
            "Soft or slightly blurred images",
        },
        "Data Pipeline"
    };

    docs_[NodeType::ImageEdges] = {
        "Image Edges",
        "An edge map instead of the photo: Canny, Sobel, Laplacian, Scharr, LoG, DoG or your own kernel. The output "
        "has one channel.",
        "Done once when the images are prepared (OpenCV, CPU), in canvas order before the first random step. "
        "Runs in training, validation and test.",
        {
            {"method", "canny, sobel, laplacian, scharr, log, dog or custom"},
            {"custom_kernel", "Custom: the kernel, typed in a grid (rows split by ';' when stored)"},
            {"custom_use", "Custom: pair (x, and the kernel transposed for y) or single"},
            {"direction", "Sobel, Scharr and a custom pair: magnitude, x, y or angle"},
            {"threshold1", "Canny: weak edge threshold (0 to 255 scale)"},
            {"threshold2", "Canny: strong edge threshold"},
            {"kernel_size", "Sobel: 1, 3, 5 or 7; Laplacian and LoG: odd up to 31"},
            {"sigma", "LoG: smoothing before the Laplacian; DoG: the finer blur"},
            {"sigma2", "DoG: the coarser blur"},
            {"keep_image", "Keep the image and add the edge map as one more channel"}
        },
        {
            "Shapes matter more than colour or texture",
            "The model's input becomes [H, W, 1], or [H, W, C + 1] with Keep image",
        },
        "Data Pipeline"
    };

    docs_[NodeType::ImageSmooth] = {
        "Image Smooth",
        "Box, median or bilateral smoothing. Image Gaussian Blur is the GPU Gaussian.",
        "Done once when the images are prepared (OpenCV, CPU), in canvas order before the first random step. "
        "Runs in training, validation and test.",
        {
            {"method", "box, median or bilateral"},
            {"kernel_size", "Odd window width"},
            {"sigma_color", "Bilateral: colour difference that still mixes"},
            {"sigma_space", "Bilateral: distance that still mixes"}
        },
        {
            "median removes salt-and-pepper specks",
            "bilateral smooths flat areas and keeps edges",
        },
        "Data Pipeline"
    };

    docs_[NodeType::ImageWarp] = {
        "Image Warp",
        "The same geometric warp for every image: four corners, three points, log-polar or linear-polar.",
        "Done once when the images are prepared (OpenCV, CPU), in canvas order before the first random step. "
        "Runs in training, validation and test.",
        {
            {"method", "four_corners, three_points, log_polar or linear_polar"},
            {"source_points", "x, y of each input point, fractions 0 to 1"},
            {"target_points", "Where each source point goes"},
            {"interpolation", "nearest, linear, cubic or lanczos"},
            {"center_x, center_y, max_radius, inverse", "Polar warps"},
            {"width, height", "Output size for corners and points; 0 = the input's"}
        },
        {
            "Straighten a fixed camera's view",
            "log_polar: a rotation becomes a shift",
        },
        "Data Pipeline"
    };

    docs_[NodeType::ImagePyramid] = {
        "Image Pyramid",
        "Halve (down) or double (up) the size with Gaussian smoothing, or keep one level of detail (Laplacian).",
        "Done once when the images are prepared (OpenCV, CPU), in canvas order before the first random step. "
        "Runs in training, validation and test.",
        {
            {"operation", "down, up or detail"},
            {"levels", "How many times; detail: which level"}
        },
        {
            "down: a quarter of the pixels with less aliasing than a plain resize",
            "detail: edges and texture only, mid-grey where flat",
        },
        "Data Pipeline"
    };

    docs_[NodeType::ImageFilter] = {
        "Image Filter",
        "One fixed kernel over every image: a classic one (sharpen, emboss, outline, Prewitt, Roberts, Kirsch, "
        "Robinson, box) or the numbers you type.",
        "Done once when the images are prepared (OpenCV, CPU), in canvas order before the first random step. "
        "Runs in training, validation and test.",
        {
            {"preset", "custom, identity, box, sharpen, emboss, outline, prewitt_x / _y, roberts_x / _y, kirsch, robinson"},
            {"direction", "Kirsch and Robinson: n, ne, e, se, s, sw, w or nw"},
            {"kernel", "custom: rows split by ';', numbers by spaces"},
            {"normalize", "Divide the kernel by its sum when it is not 0"},
            {"border", "reflect_101, reflect, replicate or zero"},
            {"output", "clip, absolute or offset (around mid-grey)"}
        },
        {
            "See what a hand-made filter does before a Conv2D learns its own",
            "Compare it with the learned kernels in the Studio Debugger's Filters view",
        },
        "Data Pipeline"
    };

    docs_[NodeType::ImageGabor] = {
        "Image Gabor",
        "A bank of striped kernels over every image: one channel per orientation and wavelength.",
        "Done once when the images are prepared (OpenCV, CPU), in canvas order before the first random step. "
        "Runs in training, validation and test.",
        {
            {"orientations", "Directions over 180 degrees, 1 to 16"},
            {"wavelengths", "Pixels per cycle, split by commas or spaces"},
            {"bandwidth", "Octaves, 0.25 to 4"},
            {"aspect", "The window's width over its length, 0.1 to 1"},
            {"response", "energy, even or odd"},
            {"keep_image", "The image's channels first, then the bank's"}
        },
        {
            "Give a small model texture and direction it would otherwise have to learn",
            "Compare the bank with a first Conv2D's learned kernels in the Studio Debugger's Filters view",
        },
        "Data Pipeline"
    };

    docs_[NodeType::AugmentationPreset] = {
        "Augmentation Preset",
        "A standard training augmentation recipe in one node; it compiles into the image transforms it stands for.",
        "flip = Horizontal Flip. cifar = Random Crop (image size, padding 4) + Horizontal Flip. "
        "cifar_cutout = cifar + cutout 16. randaugment = Horizontal Flip + RandAugment (2, 9). "
        "Training only; Normalize stays its own node.",
        {
            {"preset", "flip, cifar, cifar_cutout or randaugment"}
        },
        {
            "cifar suits small images (32 x 32); randaugment suits larger photos",
            "Replace the preset with the single nodes to tune any step"
        },
        "Data Pipeline"
    };

    docs_[NodeType::AdvancedAugment] = {
        "Advanced Augment",
        "Erases a random patch of training images, mixes training images and their labels, or applies a policy.",
        "cutout: a cutout_size square centred at a random pixel, clipped at the edges (DeVries & Taylor). "
        "random_erasing: a box of random area and aspect ratio (torchvision RandomErasing). "
        "mixup / cutmix: the batch is mixed with itself rolled by one, one lambda from Beta(alpha, alpha), "
        "labels mixed the same way (torchvision v2 MixUp / CutMix); needs Cross Entropy. "
        "randaugment: num_ops random ops out of 14 per image at strength magnitude (torchvision v2 RandAugment). "
        "autoaugment: one of the policy's 25 learned pairs of ops (torchvision v2 AutoAugment). "
        "trivialaugment: one op of 14 at a random strength (torchvision v2 TrivialAugmentWide). "
        "augmix: chains of ops mixed together and with the image (torchvision v2 AugMix). "
        "Validation and test pass through unchanged.",
        {
            {"method", "cutout, random_erasing, mixup, cutmix, randaugment, autoaugment, trivialaugment or augmix"},
            {"num_ops / magnitude", "randaugment: ops per image, and their strength bin 0 to 30"},
            {"policy", "autoaugment: imagenet, cifar10 or svhn"},
            {"magnitude_bins", "trivialaugment: strength bins (torchvision: 31)"},
            {"severity / mixture_width / chain_depth", "augmix: strength bins of 10, chains, ops per chain (-1: 1 to 3)"},
            {"probability", "Chance that a training image is erased, or a training batch mixed (0 to 1)"},
            {"alpha", "mixup / cutmix: Beta(alpha, alpha), 1.0 draws lambda uniformly; augmix: its Dirichlet weights"},
            {"cutout_size", "cutout: side of the square in pixels"},
            {"scale_min / scale_max", "random_erasing: box area as a fraction of the image"},
            {"ratio_min / ratio_max", "random_erasing: box aspect ratio (height / width)"},
            {"value", "Pixel value written into the box, 0 to 1 (before Normalize)"}
        },
        {
            "CIFAR-10 recipe: Random Crop (padding 4) -> Horizontal Flip -> cutout 16",
            "Training accuracy compares with the larger share of a mixed label",
        },
        "Data Pipeline"
    };

    docs_[NodeType::QualityAnalyzer] = {
        "Quality Analyzer",
        "Leaves blurry, too dark or bright, low-contrast and near-duplicate images out of training.",
        "Open the node and click Analyze: each image is measured once on the GPU at the Resize size. "
        "Blur is the variance of the Laplacian (low = blurry), brightness the mean luminance (0 to 255), "
        "contrast the luminance standard deviation / 255; near-duplicates share a difference hash within "
        "4 bits and the first one stays. Training leaves the rejected files out and refuses to start "
        "without a current analysis. Files are never deleted.",
        {
            {"Blur", "Reject images whose Laplacian variance is below this (at the Resize size)"},
            {"Brightness", "Reject images darker or brighter than these mean luminances"},
            {"Contrast", "Reject images whose luminance standard deviation / 255 is below this"},
            {"Near-duplicates", "Reject later copies of an image, keeping the first"}
        },
        {
            "Analyze again after adding images or changing the Resize size",
            "Changing a check re-judges the saved measurements at once",
        },
        "Data Pipeline"
    };

    docs_[NodeType::Plot] = {
        "Plot",
        "A chart of the data at this point, or on images the pictures: a gallery on an image-folder Data "
        "Input, a few samples before and after on an image step.",
        "Double-click to open the Plot window. Only the nodes above the plot run, in the background; "
        "training skips the node. On an image step the samples go through the graph's own steps up to "
        "the node; a graph edit reads them again while the window is open.",
        {
            {"plot_spec", "The plot type, columns, labels and the image settings (set in the Plot window)"}
        },
        {
            "On an image step: 8 samples, each before beside after; Other samples reads the next ones",
            "On the image folder: a gallery with a class filter, file order or random",
            "File list (table) gives the images' list with every table plot",
            "Defaults for images in Preferences > Studio > Plot node pictures",
        },
        "Visualization"
    };

    docs_[NodeType::OneHotEncode] = {
        "One-Hot Encode",
        "States the class count of the labels. "
        "[0,1,2] with 3 classes -> [[1,0,0], [0,1,0], [0,0,1]].",
        "Cross Entropy, NLL and Focal still train on class indices; one-hot rows go to the other class losses and mixup / cutmix.",
        {
            {"num_classes", "Total number of classes"}
        },
        {
            "CrossEntropyLoss doesn't need one-hot",
            "Required for some custom loss functions"
        },
        "Data Pipeline"
    };
}

} // namespace gui
