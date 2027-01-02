// Node Editor Icon Module
// Extracted from node_editor_nodes.cpp for better code organization
// Contains GetNodeIcon implementation for all icon packs

#include "node_editor.h"
#include "appearance_settings.h"
#include "../core/appearance_options.h"
#include "icons.h"
#include "IconsTabler.h"
#include "IconsRemix.h"
#include "IconsLucide.h"
#include "IconsIconoir.h"
#include "IconsPhosphor.h"

#include <imgui_internal.h>  // ImTextCharFromUtf8

#include <array>

namespace gui {

namespace {
constexpr size_t kIconPackCount = static_cast<size_t>(IconPack::Phosphor) + 1;
static_assert(kIconPackCount == cyxwiz::appearance::kNodeIconPacks.size(),
              "the pack labels follow gui::IconPack");
std::array<ImFont*, kIconPackCount> g_node_icon_fonts{};
}  // namespace

// ========== Icon Implementation ==========
const char* NodeEditor::GetNodeIcon(NodeType type) {
    return NodeIconFor(static_cast<IconPack>(NodeIconPack()), type);
}

void RegisterNodeIconFont(IconPack pack, ImFont* font) {
    const auto index = static_cast<size_t>(pack);
    if (index < kIconPackCount && pack != IconPack::FontAwesome) g_node_icon_fonts[index] = font;
}

ImFont* NodeIconFont(IconPack pack) {
    const auto index = static_cast<size_t>(pack);
    return index < kIconPackCount ? g_node_icon_fonts[index] : nullptr;
}

void ClearNodeIconFonts() { g_node_icon_fonts.fill(nullptr); }

const char* NodeIconFontFile(IconPack pack) {
    switch (pack) {
        case IconPack::Tabler: return FONT_ICON_FILE_NAME_TI;
        case IconPack::Remix: return FONT_ICON_FILE_NAME_RI;
        case IconPack::Lucide: return FONT_ICON_FILE_NAME_LU;
        case IconPack::Iconoir: return FONT_ICON_FILE_NAME_IO;
        case IconPack::Phosphor: return FONT_ICON_FILE_NAME_PH;
        case IconPack::FontAwesome: break;
    }
    return "";
}

std::vector<ImWchar> NodeIconGlyphRanges(IconPack pack) {
    ImFontGlyphRangesBuilder builder;
    for (int t = 0; t <= static_cast<int>(NodeType::Unknown); ++t) {
        const char* icon = NodeIconFor(pack, static_cast<NodeType>(t));
        if (!icon || !*icon) continue;
        unsigned int codepoint = 0;
        ImTextCharFromUtf8(&codepoint, icon, nullptr);
        if (codepoint != 0) builder.AddChar(static_cast<ImWchar>(codepoint));
    }
    ImVector<ImWchar> ranges;
    builder.BuildRanges(&ranges);
    return std::vector<ImWchar>(ranges.begin(), ranges.end());
}

namespace {
// Keep an existing pack-specific drawing when available. Missing entries borrow
// a related glyph within the same font, so private codepoints never cross packs.
constexpr NodeType IconFamily(NodeType type) {
    switch (type) {
        case NodeType::LanguagePrompts: return NodeType::TextTokenizer;
        case NodeType::LanguagePolicy: return NodeType::PolicyHead;
        case NodeType::LanguageReference: return NodeType::Embedding;
        case NodeType::LanguageScorer: return NodeType::ValueHead;
        case NodeType::LanguageRollouts: return NodeType::DataLoader;
        case NodeType::LanguageAdam: return NodeType::Adam;
        case NodeType::LanguagePPO: return NodeType::PPO;
        case NodeType::LanguageGRPO: return NodeType::Concatenate;
        case NodeType::LanguagePairs: return NodeType::DataInput;
        case NodeType::LanguageFitReward: return NodeType::CrossEntropyLoss;
        case NodeType::LanguageOutput: return NodeType::DataOutput;
        case NodeType::Adadelta:
        case NodeType::LAMB:
        case NodeType::Lion:
        case NodeType::Adamax:
        case NodeType::RAdam:
        case NodeType::Adafactor:
        case NodeType::Muon:
        case NodeType::ASGD:
        case NodeType::Rprop:
        case NodeType::LARS: return NodeType::Adam;
        case NodeType::Bidirectional: return NodeType::RNN;
        case NodeType::SelfAttention: return NodeType::MultiHeadAttention;
        case NodeType::TensorSum: return NodeType::Add;
        case NodeType::TensorMean: return NodeType::Average;
        case NodeType::TensorMax: return NodeType::ArgMax;
        case NodeType::TensorMin: return NodeType::SortRows;
        case NodeType::TensorProd:
        case NodeType::TensorDot: return NodeType::Multiply;
        case NodeType::TensorVar:
        case NodeType::TensorStd:
        case NodeType::DataProfiler:
        case NodeType::DistributionFitter: return NodeType::DescribeStats;
        case NodeType::TensorBroadcastTo: return NodeType::Split;
        case NodeType::TensorExpand:
        case NodeType::TensorReshape:
        case NodeType::Resize: return NodeType::Reshape;
        case NodeType::TensorPow:
        case NodeType::TensorSqrt:
        case NodeType::TensorAbs:
        case NodeType::TensorSign:
        case NodeType::TensorExp:
        case NodeType::TensorLog:
        case NodeType::LogTransform:
        case NodeType::PolynomialFeaturesNode:
        case NodeType::CalculatorNode:
        case NodeType::UnitConverter:
        case NodeType::NumericalDifferentiation:
        case NodeType::NumericalIntegration: return NodeType::MathFormula;
        case NodeType::TensorClip:
        case NodeType::ImageFilter: return NodeType::ThresholdFilter;
        case NodeType::TensorBatchMatMul:
        case NodeType::MatrixCalculator:
        case NodeType::LinearSolve: return NodeType::Conv2D;
        case NodeType::TensorCompare: return NodeType::Identity;
        case NodeType::TensorLogicalMask: return NodeType::OneHotEncode;
        case NodeType::TensorIndexSelect: return NodeType::SelectColumns;
        case NodeType::StepLR:
        case NodeType::CosineAnnealing:
        case NodeType::ReduceOnPlateau:
        case NodeType::ExponentialLR:
        case NodeType::WarmupScheduler:
        case NodeType::TimeSeriesLag:
        case NodeType::Differencing:
        case NodeType::TimeSeriesDecomposition:
        case NodeType::ACFNode:
        case NodeType::PACFNode:
        case NodeType::StationarityTest:
        case NodeType::SeasonalityDetector:
        case NodeType::ARIMAForecaster:
        case NodeType::ExponentialSmoothing:
        case NodeType::SeasonalNaive: return NodeType::SignalScope;
        case NodeType::DatasetInput: return NodeType::DataInput;
        case NodeType::Augmentation:
        case NodeType::ColorJitter:
        case NodeType::ImageGaussianBlur:
        case NodeType::ImagePreprocessor:
        case NodeType::AugmentationPreset:
        case NodeType::ColorTransform:
        case NodeType::MorphologyTransform:
        case NodeType::AdvancedAugment:
        case NodeType::ImageContrast:
        case NodeType::ImageDenoise:
        case NodeType::ImageSharpen:
        case NodeType::ImageEdges:
        case NodeType::ImageSmooth:
        case NodeType::ImageWarp:
        case NodeType::ImageGabor: return NodeType::DNNPreprocess;
        case NodeType::CenterCrop:
        case NodeType::RandomCrop:
        case NodeType::RandomResizedCrop: return NodeType::TableCropper;
        case NodeType::HorizontalFlip:
        case NodeType::VerticalFlip:
        case NodeType::RandomAffine:
        case NodeType::RandomPerspective: return NodeType::Permute;
        case NodeType::ImageRotate: return NodeType::TimeDistributed;
        case NodeType::Grayscale:
        case NodeType::MNISTDataset:
        case NodeType::CIFAR10Dataset:
        case NodeType::ImagePyramid:
        case NodeType::RandomGrayscale:
        case NodeType::Imshow: return NodeType::ImageFolderDataset;
        case NodeType::TextCleanNode: return NodeType::FillMissingValues;
        case NodeType::AudioInput:
        case NodeType::AudioFolderDataset: return NodeType::AudioAugmentation;
        case NodeType::GymEnvironment: return NodeType::RLEnvironment;
        case NodeType::ReplayBufferNode:
        case NodeType::HDF5Dataset: return NodeType::StreamingDataset;
        case NodeType::PolicyNetwork: return NodeType::PolicyHead;
        case NodeType::ValueNetwork: return NodeType::ValueHead;
        case NodeType::RLTraining: return NodeType::PPO;
        case NodeType::DeployToNodeEditorNode: return NodeType::DataOutput;
        case NodeType::DataConvert: return NodeType::Unpivot;
        case NodeType::VisualizeData:
        case NodeType::LinePlot:
        case NodeType::AreaPlot:
        case NodeType::ErrorBarPlot:
        case NodeType::StepPlot:
        case NodeType::ContourPlot:
        case NodeType::WireframePlot:
        case NodeType::StreamPlot:
        case NodeType::GradientDescentViz:
        case NodeType::ConvexityAnalyzer: return NodeType::Plot;
        case NodeType::BinningNode: return NodeType::GroupByAggregate;
        case NodeType::HuggingFaceDataset:
        case NodeType::KaggleDataset: return NodeType::RESTAPISource;
        case NodeType::GeometricTransform: return NodeType::View;
        case NodeType::FFTNode:
        case NodeType::IFFTNode:
        case NodeType::WaveletTransform:
        case NodeType::SpectrogramPlot: return NodeType::SineWave;
        case NodeType::Pitch:
        case NodeType::EvenLevel:
        case NodeType::VoiceActivity: return NodeType::SineWave;
        case NodeType::KaldiFilterbank: return NodeType::MelSpectrogram;
        case NodeType::Chroma: return NodeType::Spectrogram;
        case NodeType::DurationAverage: return NodeType::Average;
        case NodeType::ApplyMask: return NodeType::Conv2D;  // a grid: the mask over time and frequency
        case NodeType::AttentivePool: return NodeType::Normalize;
        case NodeType::CosineDense: return NodeType::Dense;
        case NodeType::PairedEmbeddings: return NodeType::JoinTables;  // two sides that belong together
        case NodeType::FilterDesigner: return NodeType::FilterRows;
        case NodeType::Convolution1D: return NodeType::Conv1D;
        case NodeType::TFIDFVectorizer:
        case NodeType::CountVectorizer:
        case NodeType::TokenizerNode:
        case NodeType::NERSequenceBuilder: return NodeType::TextTokenizer;
        case NodeType::SentimentAnalyzer:
        case NodeType::NamedEntityRecognizer:
        case NodeType::SequenceTagOutput: return NodeType::LabelEncoder;
        case NodeType::RegexTester: return NodeType::Lambda;
        case NodeType::JSONPathExtractor: return NodeType::JSONFile;
        case NodeType::TruncatedSVD:
        case NodeType::LinearProjection: return NodeType::PCANode;
        case NodeType::SVDNode:
        case NodeType::QRDecomposition:
        case NodeType::CholeskyDecomposition:
        case NodeType::EigenDecomposition:
        case NodeType::Heatmap: return NodeType::CorrelationMatrix;
        case NodeType::GradCAMNode:
        case NodeType::SaliencyMapNode: return NodeType::DNNDetect;
        case NodeType::LPSolver:
        case NodeType::QPSolver: return NodeType::SGD;
        case NodeType::WordFrequencyNode:
        case NodeType::RowCountCheck: return NodeType::ValueCounts;
        case NodeType::ScatterPlot:
        case NodeType::HexbinPlot:
        case NodeType::Scatter3D: return NodeType::KMeansCluster;
        case NodeType::BarChart:
        case NodeType::Histogram:
        case NodeType::BoxPlot:
        case NodeType::ViolinPlot:
        case NodeType::Whitening: return NodeType::Normalize;
        case NodeType::PieChart:
        case NodeType::PolarPlot: return NodeType::Softmax;
        case NodeType::Plot3D:
        case NodeType::SurfacePlot: return NodeType::RandomForestClassifier;
        case NodeType::QuiverPlot:
        case NodeType::TaskStart: return NodeType::RampSignal;
        case NodeType::NetworkGraph: return NodeType::Subgraph;
        case NodeType::TokenVocabulary:
        case NodeType::POSVocabulary:
        case NodeType::NERTagVocabulary: return NodeType::TextVocabulary;
        case NodeType::PairDatasetBuilder:
        case NodeType::TripletDatasetBuilder: return NodeType::Concatenate;
        case NodeType::SharedEncoder: return NodeType::TransformerEncoder;
        case NodeType::SiameseBranch: return NodeType::JoinTables;
        case NodeType::ContrastiveLoss:
        case NodeType::CosineEmbeddingLoss:
        case NodeType::TripletLoss:
        case NodeType::AngularMarginLoss:
        case NodeType::MatchingPairsLoss:
        case NodeType::FocalLoss: return NodeType::CrossEntropyLoss;
        case NodeType::PairMetrics:
        case NodeType::RetrievalMetrics: return NodeType::ClassificationMetricsNode;
        case NodeType::EmbeddingOutput:
        case NodeType::PairScoreOutput:
        case NodeType::TaskEnds: return NodeType::Output;
        case NodeType::TreeModelPredictor: return NodeType::DecisionTreeClassifier;
        case NodeType::RegressionModelPredictor: return NodeType::LinearRegressionNode;
        case NodeType::ClassicModelPredictor: return NodeType::DNNClassify;
        case NodeType::GaussianNoise: return NodeType::Dropout;
        case NodeType::TaskObservations: return NodeType::DNNFaceDetect;
        case NodeType::TaskRewards: return NodeType::Constant;
        case NodeType::TaskActions: return NodeType::Parameter;
        default: return type;
    }
}

constexpr const char* DirectIcon(IconPack pack, NodeType type) {
    // Check if Tabler icon pack is selected
    if (pack == IconPack::Tabler) {
        switch (type) {
            // Data Pipeline
            case NodeType::DataLoader:
                return ICON_TI_LOADER_2;
            case NodeType::DataSplit:
                return ICON_TI_SITEMAP;
            case NodeType::Normalize:
                return ICON_TI_CHART_BAR;
            case NodeType::OneHotEncode:
                return ICON_TI_GRID_DOTS;

            // Core Layers
            case NodeType::Dense:
                return ICON_TI_BRAIN;
            case NodeType::Flatten:
                return ICON_TI_LAYERS_SUBTRACT;

            // Convolutional Layers
            case NodeType::Conv1D:
            case NodeType::Conv2D:
            case NodeType::Conv3D:
            case NodeType::DepthwiseConv2D:
                return ICON_TI_TABLE;

            // Pooling Layers
            case NodeType::MaxPool2D:
            case NodeType::AvgPool2D:
            case NodeType::MaxPool1D:
            case NodeType::AvgPool1D:
            case NodeType::GlobalMaxPool:
            case NodeType::GlobalAvgPool:
            case NodeType::AdaptiveAvgPool:
                return ICON_TI_ARROWS_MINIMIZE;

            // Normalization Layers
            case NodeType::BatchNorm:
            case NodeType::LayerNorm:
            case NodeType::GroupNorm:
            case NodeType::InstanceNorm:
            case NodeType::SqueezeExcitation:
                return ICON_TI_CHART_BAR;

            // Regularization
            case NodeType::Dropout:
                return ICON_TI_DICE;

            // Recurrent Layers
            case NodeType::RNN:
            case NodeType::LSTM:
            case NodeType::GRU:
            case NodeType::TimeDistributed:
                return ICON_TI_ROTATE;
            case NodeType::LengthRegulator:  // token vectors stretched over their frames
                return ICON_TI_ARROW_AUTOFIT_WIDTH;
            case NodeType::MonotonicAlignment:  // the best path of characters over frames
                return ICON_TI_ROUTE;
            case NodeType::MelToAudio:
                return ICON_TI_VOLUME;
            case NodeType::Embedding:
                return ICON_TI_TYPOGRAPHY;

            // Attention & Transformer
            case NodeType::MultiHeadAttention:
            case NodeType::CrossAttention:
            case NodeType::LinearAttention:
                return ICON_TI_FOCUS_2;
            case NodeType::TransformerEncoder:
            case NodeType::CyxTransformerDecoder:
            case NodeType::TransformerDecoder:
                return ICON_TI_CPU;
            case NodeType::PositionalEncoding:
                return ICON_TI_HASH;

            // Activation Functions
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
                return ICON_TI_BOLT;
            case NodeType::Sigmoid:
                return ICON_TI_ACTIVITY;
            case NodeType::Tanh:
                return ICON_TI_WAVE_SQUARE;
            case NodeType::Softmax:
                return ICON_TI_CHART_PIE;

            // Shape Operations
            case NodeType::Reshape:
            case NodeType::View:
                return ICON_TI_ARROWS_MAXIMIZE;
            case NodeType::Permute:
                return ICON_TI_ARROWS_SHUFFLE;
            case NodeType::Squeeze:
            case NodeType::Unsqueeze:
                return ICON_TI_ARROWS_DIAGONAL_MINIMIZE;
            case NodeType::Split:
                return ICON_TI_SITEMAP;

            // Merge Operations
            case NodeType::Concatenate:
                return ICON_TI_LINK;
            case NodeType::Add:
                return ICON_TI_PLUS;
            case NodeType::Multiply:
                return ICON_TI_X;
            case NodeType::Average:
                return ICON_TI_CHART_LINE;

            // Output
            case NodeType::Output:
                return ICON_TI_CIRCLE_CHECK;

            // Loss Functions
            case NodeType::MSELoss:
            case NodeType::L1Loss:
            case NodeType::SmoothL1Loss:
            case NodeType::HuberLoss:
                return ICON_TI_CALCULATOR;
            case NodeType::CrossEntropyLoss:
            case NodeType::BCELoss:
            case NodeType::BCEWithLogits:
            case NodeType::NLLLoss:
            case NodeType::PreferencePairLoss:
            case NodeType::CoxLoss:
            case NodeType::SISDRLoss:
            case NodeType::MultiResolutionStftLoss:
            case NodeType::SoftDiceLoss:
            case NodeType::TverskyLoss:
            case NodeType::JaccardLoss:
                return ICON_TI_SCALE;

            // Optimizers
            case NodeType::SGD:
            case NodeType::Adam:
            case NodeType::AdamW:
            case NodeType::RMSprop:
            case NodeType::Adagrad:
            case NodeType::NAdam:
                return ICON_TI_ADJUSTMENTS;

            // Learning Rate Schedulers
            case NodeType::StepLR:
            case NodeType::CosineAnnealing:
            case NodeType::ReduceOnPlateau:
            case NodeType::ExponentialLR:
            case NodeType::WarmupScheduler:
                return ICON_TI_CHART_LINE;

            // Regularization Nodes
            case NodeType::L1Regularization:
            case NodeType::L2Regularization:
            case NodeType::ElasticNet:
                return ICON_TI_FILTER;

            // Utility Nodes
            case NodeType::Lambda:
                return ICON_TI_CODE;
            case NodeType::Identity:
                return ICON_TI_EQUAL;
            case NodeType::Constant:
                return ICON_TI_CIRCLE;
            case NodeType::Parameter:
                return ICON_TI_SETTINGS;

            // Signal / Control
            case NodeType::SignalSlider:
                return ICON_TI_ADJUSTMENTS_ALT;
            case NodeType::SineWave:
            case NodeType::StepSignal:
                return ICON_TI_WAVE_SINE;
            case NodeType::RampSignal:
                return ICON_TI_ARROW_UP_RIGHT;
            case NodeType::SignalScope:
                return ICON_TI_CHART_LINE;

            // Subgraph
            case NodeType::Subgraph:
                return ICON_TI_RECTANGLE_GROUP;

            // DNN Inference Nodes
            case NodeType::DNNModelLoad:
                return ICON_TI_BRAIN;
            case NodeType::DNNDetect:
            case NodeType::DNNFaceDetect:
                return ICON_TI_SCAN;
            case NodeType::DNNClassify:
                return ICON_TI_TAG;
            case NodeType::DNNPoseEstimate:
                return ICON_TI_USER;
            case NodeType::DNNPreprocess:
                return ICON_TI_WAND;
            case NodeType::PretrainedYOLO:
            case NodeType::PretrainedMobileNet:
            case NodeType::PretrainedOpenPose:
            case NodeType::PretrainedFaceNet:
                return ICON_TI_BRAIN;
            case NodeType::NonMaxSuppression:
            case NodeType::ThresholdFilter:
                return ICON_TI_FILTER;
            case NodeType::ArgMax:
            case NodeType::TopK:
                return ICON_TI_ARROW_UP_RIGHT;

            // Text Processing
            case NodeType::WordEmbeddings:
            case NodeType::TextTokenizer:
                return ICON_TI_TYPOGRAPHY;
            case NodeType::TextVocabulary:
                return ICON_TI_BOOK;
            case NodeType::TextPadding:
                return ICON_TI_ALIGN_LEFT;

            // Upsampling
            case NodeType::ConvTranspose2D:
            case NodeType::Upsample:
            case NodeType::PixelShuffle:
                return ICON_TI_ARROWS_MAXIMIZE;

            // Time-Series
            case NodeType::TimeSeriesSegment:
            case NodeType::TimeSeriesWindow:
            case NodeType::TimeSeriesFeatures:
            case NodeType::TimeSeriesSplit:
                return ICON_TI_CHART_LINE;

            // Audio
            case NodeType::AudioAugmentation:
                return ICON_TI_MUSIC;
            case NodeType::Spectrogram:
            case NodeType::MelSpectrogram:
            case NodeType::MFCC:
                return ICON_TI_WAVE_SQUARE;

            // RL
            case NodeType::RLEnvironment:
                return ICON_TI_FOCUS_2;
            case NodeType::PolicyHead:
            case NodeType::ValueHead:
            case NodeType::QHead:
                return ICON_TI_BRAIN;
            case NodeType::PPO:
            case NodeType::SAC:
            case NodeType::TD3:
            case NodeType::DQN:
                return ICON_TI_SCAN;

            // Smart I/O Nodes
            case NodeType::DataInput:
                return ICON_TI_FILE_IMPORT;
            case NodeType::DataOutput:
                return ICON_TI_FILE_EXPORT;

            // Legacy Data Source Nodes (File Formats)
            case NodeType::CSVFile:
            case NodeType::TSVFile:
            case NodeType::ExcelFile:
                return ICON_TI_FILE_SPREADSHEET;
            case NodeType::SQLQuery:
                return ICON_TI_FILE_DATABASE;
            case NodeType::ParquetFile:
            case NodeType::FeatherFile:
            case NodeType::ArrowIPCFile:
            case NodeType::NumPyFile:
                return ICON_TI_FILE_ANALYTICS;
            case NodeType::JSONFile:
            case NodeType::ARFFFile:
                return ICON_TI_FILE_CODE;
            case NodeType::TXTFile:
            case NodeType::TextCorpusDataset:
                return ICON_TI_FILE_TEXT;
            case NodeType::RESTAPISource:
                return ICON_TI_API;
            case NodeType::ImageCSVDataset:
            case NodeType::ImageFolderDataset:
            case NodeType::FashionMNISTDataset:
            case NodeType::CIFAR100Dataset:
                return ICON_TI_PHOTO;
            case NodeType::StreamingDataset:
            case NodeType::TimeSeriesCSV:
                return ICON_TI_DATABASE;

            // Data Transform Nodes
            case NodeType::FilterRows:
                return ICON_TI_FILTER_EDIT;
            case NodeType::SelectColumns:
                return ICON_TI_COLUMNS;
            case NodeType::JoinTables:
                return ICON_TI_ARROW_MERGE;
            case NodeType::GroupByAggregate:
                return ICON_TI_HIERARCHY;
            case NodeType::SortRows:
                return ICON_TI_SORT_ASCENDING;
            case NodeType::FillMissingValues:
                return ICON_TI_TRANSFORM;
            case NodeType::RemoveDuplicateRows:
                return ICON_TI_TRASH;
            case NodeType::PivotTable:
            case NodeType::Unpivot:
                return ICON_TI_SWITCH;
            case NodeType::UnionTables:
            case NodeType::RowAppender:
                return ICON_TI_STACK;
            case NodeType::RenameColumns:
                return ICON_TI_REPLACE;

            // Analytics Nodes
            case NodeType::DescribeStats:
                return ICON_TI_REPORT_ANALYTICS;
            case NodeType::Plot:
                return ICON_TI_CHART_DOTS;
            case NodeType::Dashboard:
                return ICON_TI_LAYOUT_COLUMNS;
            case NodeType::SampleRows:
                return ICON_TI_DICE;
            case NodeType::CorrelationMatrix:
                return ICON_TI_CHART_RADAR;
            case NodeType::ValueCounts:
                return ICON_TI_PERCENTAGE;
            case NodeType::CrossTabulation:
                return ICON_TI_GRID_3X3;

            // Data Export Nodes
            case NodeType::ExportCSV:
            case NodeType::ExportExcel:
                return ICON_TI_FILE_SPREADSHEET;
            case NodeType::ExportParquet:
                return ICON_TI_FILE_ANALYTICS;
            case NodeType::ExportSQL:
                return ICON_TI_FILE_DATABASE;
            case NodeType::ExportJSON:
                return ICON_TI_FILE_CODE;

            // KNIME-Style Table Manipulation Nodes
            case NodeType::RowToColumnNames:
                return ICON_TI_LAYOUT_ROWS;
            case NodeType::TableSplitter:
                return ICON_TI_ARROWS_SPLIT;
            case NodeType::CellExtractor:
            case NodeType::CellUpdater:
                return ICON_TI_CELL;
            case NodeType::TableCropper:
                return ICON_TI_CROP;
            case NodeType::ColumnAppender:
                return ICON_TI_LAYOUT_COLUMNS;
            case NodeType::StringManipulation:
                return ICON_TI_TEXT_WRAP;
            case NodeType::MathFormula:
                return ICON_TI_MATH_FUNCTION;
            case NodeType::RuleEngine:
                return ICON_TI_RULE;

            // Machine Learning Algorithms - Clustering
            case NodeType::KMeansCluster:
                return ICON_TI_CIRCLES;
            case NodeType::DBSCANCluster:
                return ICON_TI_AFFILIATE;
            case NodeType::HierarchicalCluster:
                return ICON_TI_TIMELINE;
            case NodeType::GMMCluster:
                return ICON_TI_CHART_RADAR;

            // Machine Learning - Dimensionality Reduction
            case NodeType::PCANode:
            case NodeType::TSNENode:
            case NodeType::UMAPNode:
                return ICON_TI_3D_CUBE_SPHERE;

            // Machine Learning - Classification
            case NodeType::DecisionTreeClassifier:
                return ICON_TI_BINARY_TREE;
            case NodeType::RandomForestClassifier:
                return ICON_TI_PLANT;
            case NodeType::GradientBoostingClassifier:
                return ICON_TI_CHART_CANDLE;
            case NodeType::TreeModelPredictor:
            case NodeType::ClassicModelPredictor:
                return ICON_TI_FILE_ANALYTICS;
            case NodeType::SVMClassifier:
            case NodeType::SVMRegressor:
                return ICON_TI_VECTOR;
            case NodeType::KNNClassifier:
                return ICON_TI_TARGET;
            case NodeType::NaiveBayesClassifier:
                return ICON_TI_CHART_PIE;
            case NodeType::LogisticRegressionNode:
            case NodeType::CoxModel:
            case NodeType::CombinePredictions:
            case NodeType::LinearRegressionNode:
            case NodeType::PolynomialRegressionNode:
                return ICON_TI_CHART_LINE;

            // Model Evaluation Nodes
            case NodeType::ConfusionMatrixNode:
                return ICON_TI_CHECKBOX;
            case NodeType::ROCCurveNode:
            case NodeType::PRCurveNode:
                return ICON_TI_CHART_AREA;
            case NodeType::LearningCurvesNode:
                return ICON_TI_TRENDING_UP;
            case NodeType::FeatureImportanceNode:
                return ICON_TI_CHART_BAR;
            case NodeType::CrossValidationNode:
                return ICON_TI_COPY;
            case NodeType::RegressionMetricsNode:
            case NodeType::PortfolioWeights:
            case NodeType::HypothesisTest:
            case NodeType::ClassificationMetricsNode:
            case NodeType::TestEvaluationNode:
                return ICON_TI_LIST_NUMBERS;

            // Data Preprocessing Nodes
            case NodeType::StandardScaler:
            case NodeType::MinMaxScaler:
            case NodeType::RobustScaler:
            case NodeType::MaxAbsScaler:
            case NodeType::QuantileTransform:
            case NodeType::PowerTransform:
                return ICON_TI_RULER;
            case NodeType::LabelEncoder:
            case NodeType::OrdinalEncoder:
            case NodeType::TargetEncoder:
                return ICON_TI_ABC;

            // Advanced Preprocessing
            case NodeType::OutlierDetector:
                return ICON_TI_BUG;
            case NodeType::QualityAnalyzer:
                return ICON_TI_PHOTO;
            case NodeType::DataValidator:
                return ICON_TI_CHECKBOX;

            case NodeType::PluginCustom:
                return ICON_TI_PLUG;

            case NodeType::Unknown:
                return ICON_TI_CIRCLE_NODES;
            default: return nullptr;
        }
    }

    // Remix Icon pack
    if (pack == IconPack::Remix) {
        switch (type) {
            // Data Pipeline
            case NodeType::DataLoader:
                return ICON_RI_DATABASE;
            case NodeType::DataSplit:
                return ICON_RI_NODE_TREE;
            case NodeType::Normalize:
            case NodeType::BatchNorm:
            case NodeType::LayerNorm:
            case NodeType::GroupNorm:
            case NodeType::InstanceNorm:
            case NodeType::SqueezeExcitation:
                return ICON_RI_BAR_CHART;

            // Core Layers
            case NodeType::Dense:
            case NodeType::DNNModelLoad:
            case NodeType::PolicyHead:
            case NodeType::ValueHead:
            case NodeType::QHead:
            case NodeType::PretrainedYOLO:
            case NodeType::PretrainedMobileNet:
            case NodeType::PretrainedOpenPose:
            case NodeType::PretrainedFaceNet:
                return ICON_RI_BRAIN;
            case NodeType::Flatten:
            case NodeType::GroupByAggregate:
            case NodeType::UnionTables:
            case NodeType::RowAppender:
                return ICON_RI_STACK;

            // Convolutional Layers
            case NodeType::Conv1D:
            case NodeType::Conv2D:
            case NodeType::Conv3D:
            case NodeType::DepthwiseConv2D:
            case NodeType::PivotTable:
            case NodeType::Unpivot:
            case NodeType::CorrelationMatrix:
                return ICON_RI_GRID;

            // Pooling Layers
            case NodeType::MaxPool2D:
            case NodeType::AvgPool2D:
            case NodeType::MaxPool1D:
            case NodeType::AvgPool1D:
            case NodeType::GlobalMaxPool:
            case NodeType::GlobalAvgPool:
            case NodeType::AdaptiveAvgPool:
            case NodeType::Squeeze:
            case NodeType::Unsqueeze:
            case NodeType::TableCropper:
            case NodeType::PCANode:
            case NodeType::TSNENode:
            case NodeType::UMAPNode:
                return ICON_RI_BOX;

            // Regularization
            case NodeType::Dropout:
            case NodeType::SampleRows:
                return ICON_RI_SCATTER;

            // Recurrent Layers
            case NodeType::RNN:
            case NodeType::LSTM:
            case NodeType::GRU:
            case NodeType::TimeDistributed:
                return ICON_RI_REFRESH;
            case NodeType::LengthRegulator:  // token vectors stretched over their frames
                return ICON_RI_EXPAND_WIDTH;
            case NodeType::MonotonicAlignment:  // the best path of characters over frames
                return ICON_RI_ROUTE;
            case NodeType::MelToAudio:
                return ICON_RI_VOLUME_UP;
            case NodeType::Embedding:
            case NodeType::WordEmbeddings:
            case NodeType::TextTokenizer:
            case NodeType::StringManipulation:
                return ICON_RI_TEXT;

            // Attention & Transformer
            case NodeType::MultiHeadAttention:
            case NodeType::CrossAttention:
            case NodeType::LinearAttention:
            case NodeType::RLEnvironment:
            case NodeType::KNNClassifier:
                return ICON_RI_TARGET;
            case NodeType::TransformerEncoder:
            case NodeType::CyxTransformerDecoder:
            case NodeType::TransformerDecoder:
                return ICON_RI_CPU;
            case NodeType::PositionalEncoding:
            case NodeType::ValueCounts:
                return ICON_RI_BOLD;

            // Activation Functions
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
                return ICON_RI_FLASHLIGHT;
            case NodeType::Sigmoid:
            case NodeType::Spectrogram:
            case NodeType::MelSpectrogram:
            case NodeType::MFCC:
            case NodeType::SineWave:
            case NodeType::StepSignal:
            case NodeType::Tanh:
                return ICON_RI_PULSE;
            case NodeType::Softmax:
            case NodeType::GMMCluster:
            case NodeType::NaiveBayesClassifier:
                return ICON_RI_PIE_CHART;

            // Shape Operations
            case NodeType::Reshape:
            case NodeType::View:
            case NodeType::ConvTranspose2D:
            case NodeType::Upsample:
            case NodeType::PixelShuffle:
                return ICON_RI_BOX;
            case NodeType::Permute:
                return ICON_RI_SHUFFLE;
            case NodeType::Split:
            case NodeType::TableSplitter:
            case NodeType::HierarchicalCluster:
            case NodeType::DecisionTreeClassifier:
            case NodeType::TreeModelPredictor:
                return ICON_RI_NODE_TREE;

            // Merge Operations
            case NodeType::Concatenate:
            case NodeType::JoinTables:
                return ICON_RI_MERGE;
            case NodeType::Add:
                return ICON_RI_ADD;
            case NodeType::Multiply:
                return ICON_RI_CLOSE;
            case NodeType::Average:
            case NodeType::TimeSeriesSegment:
            case NodeType::TimeSeriesWindow:
            case NodeType::TimeSeriesFeatures:
            case NodeType::TimeSeriesSplit:
            case NodeType::SeasonalNaive:
            case NodeType::SignalScope:
            case NodeType::Plot:
            case NodeType::Dashboard:
            case NodeType::LearningCurvesNode:
            case NodeType::ROCCurveNode:
            case NodeType::PRCurveNode:
            case NodeType::GradientBoostingClassifier:
            case NodeType::LogisticRegressionNode:
            case NodeType::CoxModel:
            case NodeType::CombinePredictions:
            case NodeType::LinearRegressionNode:
            case NodeType::PolynomialRegressionNode:
                return ICON_RI_LINE_CHART;

            // Output
            case NodeType::Output:
            case NodeType::DataValidator:
                return ICON_RI_CHECK;

            // Loss Functions
            case NodeType::MSELoss:
            case NodeType::L1Loss:
            case NodeType::SmoothL1Loss:
            case NodeType::HuberLoss:
            case NodeType::MathFormula:
            case NodeType::RegressionMetricsNode:
            case NodeType::PortfolioWeights:
            case NodeType::HypothesisTest:
            case NodeType::ClassificationMetricsNode:
            case NodeType::TestEvaluationNode:
                return ICON_RI_CALCULATOR;
            case NodeType::CrossEntropyLoss:
            case NodeType::BCELoss:
            case NodeType::BCEWithLogits:
            case NodeType::NLLLoss:
            case NodeType::PreferencePairLoss:
            case NodeType::CoxLoss:
            case NodeType::SISDRLoss:
            case NodeType::MultiResolutionStftLoss:
            case NodeType::SoftDiceLoss:
            case NodeType::TverskyLoss:
            case NodeType::JaccardLoss:
                return ICON_RI_FUNCTION;

            // Optimizers
            case NodeType::SGD:
            case NodeType::Adam:
            case NodeType::AdamW:
            case NodeType::RMSprop:
            case NodeType::Adagrad:
            case NodeType::NAdam:
            case NodeType::StandardScaler:
            case NodeType::MinMaxScaler:
            case NodeType::RobustScaler:
            case NodeType::MaxAbsScaler:
            case NodeType::QuantileTransform:
            case NodeType::PowerTransform:
            case NodeType::SignalSlider:
                return ICON_RI_SETTINGS;

            // Learning Rate Schedulers
            case NodeType::StepLR:
            case NodeType::CosineAnnealing:
            case NodeType::ReduceOnPlateau:
            case NodeType::ExponentialLR:
            case NodeType::WarmupScheduler:
                return ICON_RI_LINE_CHART;

            // Regularization Nodes
            case NodeType::L1Regularization:
            case NodeType::L2Regularization:
            case NodeType::ElasticNet:
            case NodeType::FilterRows:
            case NodeType::NonMaxSuppression:
            case NodeType::ThresholdFilter:
                return ICON_RI_FILTER;

            // Utility Nodes
            case NodeType::Lambda:
            case NodeType::RuleEngine:
                return ICON_RI_CODE;
            case NodeType::Identity:
                return ICON_RI_SUBTRACT;
            case NodeType::Constant:
            case NodeType::CellExtractor:
            case NodeType::CellUpdater:
            case NodeType::SVMClassifier:
            case NodeType::SVMRegressor:
                return ICON_RI_SQUARE;
            case NodeType::Parameter:
                return ICON_RI_SETTINGS;

            // Signal / Control
            case NodeType::RampSignal:
            case NodeType::ArgMax:
            case NodeType::TopK:
                return ICON_RI_ARROW_UP;

            // Subgraph
            case NodeType::Subgraph:
                return ICON_RI_APPS;

            // DNN Inference Nodes
            case NodeType::DNNDetect:
            case NodeType::DNNFaceDetect:
            case NodeType::PPO:
            case NodeType::SAC:
            case NodeType::TD3:
            case NodeType::DQN:
                return ICON_RI_SEARCH;
            case NodeType::DNNClassify:
            case NodeType::LabelEncoder:
            case NodeType::OrdinalEncoder:
            case NodeType::TargetEncoder:
                return ICON_RI_BOLD;
            case NodeType::DNNPoseEstimate:
                return ICON_RI_ROBOT;
            case NodeType::DNNPreprocess:
                return ICON_RI_SPARKLING;

            // Text Processing
            case NodeType::TextVocabulary:
                return ICON_RI_FILE_LIST;
            case NodeType::TextPadding:
                return ICON_RI_TEXT;

            // Audio
            case NodeType::AudioAugmentation:
                return ICON_RI_MUSIC;

            // RL
            case NodeType::SQLQuery:
            case NodeType::StreamingDataset:
            case NodeType::TimeSeriesCSV:
            case NodeType::ExportSQL:
                return ICON_RI_DATABASE;

            // Smart I/O Nodes
            case NodeType::DataInput:
                return ICON_RI_IMPORT;
            case NodeType::DataOutput:
                return ICON_RI_EXPORT;

            // File Formats
            case NodeType::CSVFile:
            case NodeType::TSVFile:
            case NodeType::ExcelFile:
            case NodeType::ExportCSV:
            case NodeType::ExportExcel:
                return ICON_RI_FILE_EXCEL;
            case NodeType::ParquetFile:
            case NodeType::FeatherFile:
            case NodeType::ArrowIPCFile:
            case NodeType::NumPyFile:
            case NodeType::ExportParquet:
                return ICON_RI_FILE_LIST;
            case NodeType::JSONFile:
            case NodeType::ARFFFile:
            case NodeType::ExportJSON:
                return ICON_RI_FILE_CODE;
            case NodeType::TXTFile:
            case NodeType::TextCorpusDataset:
                return ICON_RI_FILE_TEXT;
            case NodeType::RESTAPISource:
                return ICON_RI_SERVER;
            case NodeType::ImageCSVDataset:
            case NodeType::ImageFolderDataset:
            case NodeType::FashionMNISTDataset:
            case NodeType::CIFAR100Dataset:
            case NodeType::QualityAnalyzer:
                return ICON_RI_IMAGE;

            // Data Transform Nodes
            case NodeType::SelectColumns:
            case NodeType::ColumnAppender:
            case NodeType::CrossTabulation:
            case NodeType::ConfusionMatrixNode:
                return ICON_RI_GRID;
            case NodeType::SortRows:
                return ICON_RI_SORT;
            case NodeType::FillMissingValues:
                return ICON_RI_SPARKLING;
            case NodeType::RemoveDuplicateRows:
                return ICON_RI_CUT;
            case NodeType::RenameColumns:
            case NodeType::RowToColumnNames:
                return ICON_RI_EDIT;

            // Analytics Nodes
            case NodeType::DescribeStats:
            case NodeType::FeatureImportanceNode:
                return ICON_RI_BAR_CHART;

            // ML Algorithms
            case NodeType::KMeansCluster:
            case NodeType::DBSCANCluster:
                return ICON_RI_CIRCLE;
            case NodeType::RandomForestClassifier:
                return ICON_RI_STACK;
            case NodeType::CrossValidationNode:
                return ICON_RI_FILE_COPY;
            case NodeType::OutlierDetector:
                return ICON_RI_BUG;
            case NodeType::OneHotEncode:
                return ICON_RI_GRID;

            case NodeType::PluginCustom:
                return ICON_RI_PLUGIN;

            case NodeType::Unknown:
                return ICON_RI_APPS;
            default: return nullptr;
        }
    }

    // Lucide Icon pack
    if (pack == IconPack::Lucide) {
        switch (type) {
            // Data Pipeline
            case NodeType::DataLoader:
            case NodeType::SQLQuery:
            case NodeType::StreamingDataset:
            case NodeType::TimeSeriesCSV:
            case NodeType::ExportSQL:
                return ICON_LU_DATABASE;
            case NodeType::DNNPreprocess:
            case NodeType::FillMissingValues:
                return ICON_LU_SPARKLES;
            case NodeType::DataSplit:
            case NodeType::Split:
            case NodeType::TableSplitter:
            case NodeType::HierarchicalCluster:
            case NodeType::DecisionTreeClassifier:
                return ICON_LU_SITEMAP;
            case NodeType::Normalize:
            case NodeType::BatchNorm:
            case NodeType::LayerNorm:
            case NodeType::GroupNorm:
            case NodeType::InstanceNorm:
            case NodeType::SqueezeExcitation:
            case NodeType::DescribeStats:
            case NodeType::FeatureImportanceNode:
                return ICON_LU_BAR_CHART;

            // Core Layers
            case NodeType::Dense:
            case NodeType::DNNModelLoad:
            case NodeType::PolicyHead:
            case NodeType::ValueHead:
            case NodeType::QHead:
            case NodeType::PretrainedYOLO:
            case NodeType::PretrainedMobileNet:
            case NodeType::PretrainedOpenPose:
            case NodeType::PretrainedFaceNet:
                return ICON_LU_BRAIN;
            case NodeType::Flatten:
            case NodeType::GroupByAggregate:
            case NodeType::UnionTables:
            case NodeType::RowAppender:
            case NodeType::RandomForestClassifier:
                return ICON_LU_LAYERS;

            // Convolutional Layers
            case NodeType::Conv1D:
            case NodeType::Conv2D:
            case NodeType::Conv3D:
            case NodeType::DepthwiseConv2D:
            case NodeType::PivotTable:
            case NodeType::Unpivot:
            case NodeType::CorrelationMatrix:
            case NodeType::SelectColumns:
            case NodeType::ColumnAppender:
            case NodeType::CrossTabulation:
            case NodeType::ConfusionMatrixNode:
            case NodeType::OneHotEncode:
                return ICON_LU_GRID_3X3;

            // Pooling Layers
            case NodeType::MaxPool2D:
            case NodeType::AvgPool2D:
            case NodeType::MaxPool1D:
            case NodeType::AvgPool1D:
            case NodeType::GlobalMaxPool:
            case NodeType::GlobalAvgPool:
            case NodeType::AdaptiveAvgPool:
            case NodeType::Squeeze:
            case NodeType::Unsqueeze:
            case NodeType::TableCropper:
            case NodeType::PCANode:
            case NodeType::TSNENode:
            case NodeType::UMAPNode:
            case NodeType::Reshape:
            case NodeType::View:
            case NodeType::ConvTranspose2D:
            case NodeType::Upsample:
            case NodeType::PixelShuffle:
                return ICON_LU_BOX;

            // Regularization
            case NodeType::Dropout:
            case NodeType::SampleRows:
                return ICON_LU_SCATTER_CHART;

            // Recurrent Layers
            case NodeType::RNN:
            case NodeType::LSTM:
            case NodeType::GRU:
            case NodeType::TimeDistributed:
                return ICON_LU_REPEAT;
            case NodeType::LengthRegulator:  // token vectors stretched over their frames
                return ICON_LU_STRETCH_HORIZONTAL;
            case NodeType::MonotonicAlignment:  // the best path of characters over frames
                return ICON_LU_ROUTE;
            case NodeType::MelToAudio:
                return ICON_LU_VOLUME_2;
            case NodeType::Embedding:
            case NodeType::WordEmbeddings:
            case NodeType::TextTokenizer:
            case NodeType::StringManipulation:
                return ICON_LU_TYPE;
            case NodeType::TextVocabulary:
                return ICON_LU_LIST;
            case NodeType::TextPadding:
                return ICON_LU_ALIGN_LEFT;

            // Attention & Transformer
            case NodeType::MultiHeadAttention:
            case NodeType::CrossAttention:
            case NodeType::LinearAttention:
            case NodeType::RLEnvironment:
            case NodeType::KNNClassifier:
                return ICON_LU_TARGET;
            case NodeType::TransformerEncoder:
            case NodeType::CyxTransformerDecoder:
            case NodeType::TransformerDecoder:
                return ICON_LU_CPU;
            case NodeType::PositionalEncoding:
            case NodeType::ValueCounts:
                return ICON_LU_HASH;

            // Activation Functions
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
                return ICON_LU_ZAP;
            case NodeType::Sigmoid:
            case NodeType::Spectrogram:
            case NodeType::MelSpectrogram:
            case NodeType::MFCC:
            case NodeType::SineWave:
            case NodeType::StepSignal:
            case NodeType::Tanh:
                return ICON_LU_ACTIVITY;
            case NodeType::Softmax:
            case NodeType::GMMCluster:
            case NodeType::NaiveBayesClassifier:
                return ICON_LU_PIE_CHART;

            // Shape Operations
            case NodeType::Permute:
                return ICON_LU_SHUFFLE;

            // Merge Operations
            case NodeType::Concatenate:
            case NodeType::JoinTables:
                return ICON_LU_LINK;
            case NodeType::Add:
                return ICON_LU_PLUS;
            case NodeType::Multiply:
                return ICON_LU_X;
            case NodeType::Average:
            case NodeType::TimeSeriesSegment:
            case NodeType::TimeSeriesWindow:
            case NodeType::TimeSeriesFeatures:
            case NodeType::TimeSeriesSplit:
            case NodeType::SignalScope:
            case NodeType::Plot:
            case NodeType::Dashboard:
            case NodeType::LearningCurvesNode:
            case NodeType::ROCCurveNode:
            case NodeType::PRCurveNode:
            case NodeType::GradientBoostingClassifier:
            case NodeType::LogisticRegressionNode:
            case NodeType::CoxModel:
            case NodeType::CombinePredictions:
            case NodeType::LinearRegressionNode:
            case NodeType::PolynomialRegressionNode:
                return ICON_LU_LINE_CHART;

            // Output
            case NodeType::Output:
            case NodeType::DataValidator:
                return ICON_LU_CHECK_CIRCLE;

            // Loss Functions
            case NodeType::MSELoss:
            case NodeType::L1Loss:
            case NodeType::SmoothL1Loss:
            case NodeType::HuberLoss:
            case NodeType::MathFormula:
            case NodeType::RegressionMetricsNode:
            case NodeType::PortfolioWeights:
            case NodeType::HypothesisTest:
            case NodeType::ClassificationMetricsNode:
            case NodeType::TestEvaluationNode:
                return ICON_LU_CALCULATOR;
            case NodeType::CrossEntropyLoss:
            case NodeType::BCELoss:
            case NodeType::BCEWithLogits:
            case NodeType::NLLLoss:
            case NodeType::PreferencePairLoss:
            case NodeType::CoxLoss:
            case NodeType::SISDRLoss:
            case NodeType::MultiResolutionStftLoss:
            case NodeType::SoftDiceLoss:
            case NodeType::TverskyLoss:
            case NodeType::JaccardLoss:
                return ICON_LU_FUNCTION_SQUARE;

            // Optimizers & Scalers
            case NodeType::SGD:
            case NodeType::Adam:
            case NodeType::AdamW:
            case NodeType::RMSprop:
            case NodeType::Adagrad:
            case NodeType::NAdam:
            case NodeType::StandardScaler:
            case NodeType::MinMaxScaler:
            case NodeType::RobustScaler:
            case NodeType::MaxAbsScaler:
            case NodeType::QuantileTransform:
            case NodeType::PowerTransform:
            case NodeType::SignalSlider:
            case NodeType::Parameter:
                return ICON_LU_SETTINGS;

            // Regularization Nodes
            case NodeType::L1Regularization:
            case NodeType::L2Regularization:
            case NodeType::ElasticNet:
            case NodeType::FilterRows:
            case NodeType::NonMaxSuppression:
            case NodeType::ThresholdFilter:
                return ICON_LU_FILTER;

            // Utility Nodes
            case NodeType::Lambda:
            case NodeType::RuleEngine:
                return ICON_LU_CODE;
            case NodeType::Identity:
                return ICON_LU_EQUAL;
            case NodeType::Constant:
            case NodeType::CellExtractor:
            case NodeType::CellUpdater:
            case NodeType::SVMClassifier:
            case NodeType::SVMRegressor:
                return ICON_LU_SQUARE;

            // Signal / Control
            case NodeType::RampSignal:
            case NodeType::ArgMax:
            case NodeType::TopK:
                return ICON_LU_TRENDING_UP;

            // Subgraph
            case NodeType::Subgraph:
                return ICON_LU_WORKFLOW;

            // DNN Inference Nodes
            case NodeType::DNNDetect:
            case NodeType::DNNFaceDetect:
            case NodeType::PPO:
            case NodeType::SAC:
            case NodeType::TD3:
            case NodeType::DQN:
                return ICON_LU_SEARCH;
            case NodeType::DNNClassify:
            case NodeType::LabelEncoder:
            case NodeType::OrdinalEncoder:
            case NodeType::TargetEncoder:
                return ICON_LU_TAGS;
            case NodeType::DNNPoseEstimate:
                return ICON_LU_BOT;

            // Audio
            case NodeType::AudioAugmentation:
                return ICON_LU_MUSIC;

            // Smart I/O Nodes
            case NodeType::DataInput:
                return ICON_LU_IMPORT;
            case NodeType::DataOutput:
                return ICON_LU_DOWNLOAD;

            // File Formats
            case NodeType::CSVFile:
            case NodeType::TSVFile:
            case NodeType::ExcelFile:
            case NodeType::ExportCSV:
            case NodeType::ExportExcel:
                return ICON_LU_FILE_SPREADSHEET;
            case NodeType::ParquetFile:
            case NodeType::FeatherFile:
            case NodeType::ArrowIPCFile:
            case NodeType::NumPyFile:
            case NodeType::ExportParquet:
                return ICON_LU_FILE_TEXT;
            case NodeType::JSONFile:
            case NodeType::ARFFFile:
            case NodeType::ExportJSON:
                return ICON_LU_FILE_CODE;
            case NodeType::TXTFile:
            case NodeType::TextCorpusDataset:
                return ICON_LU_FILE_TEXT;
            case NodeType::RESTAPISource:
                return ICON_LU_SERVER;
            case NodeType::ImageCSVDataset:
            case NodeType::ImageFolderDataset:
            case NodeType::FashionMNISTDataset:
            case NodeType::CIFAR100Dataset:
            case NodeType::QualityAnalyzer:
                return ICON_LU_IMAGE;

            // Data Transform Nodes
            case NodeType::SortRows:
                return ICON_LU_SORT_ASC;
            case NodeType::RemoveDuplicateRows:
                return ICON_LU_TRASH_2;
            case NodeType::RenameColumns:
            case NodeType::RowToColumnNames:
                return ICON_LU_EDIT;

            // ML Algorithms
            case NodeType::KMeansCluster:
            case NodeType::DBSCANCluster:
                return ICON_LU_CIRCLE;
            case NodeType::CrossValidationNode:
                return ICON_LU_COPY;
            case NodeType::OutlierDetector:
                return ICON_LU_BUG;

            case NodeType::PluginCustom:
                return ICON_LU_PLUG;

            case NodeType::Unknown:
                return ICON_LU_NETWORK;
            default: return nullptr;
        }
    }

    // Iconoir Icon pack
    if (pack == IconPack::Iconoir) {
        switch (type) {
            // Data Pipeline
            case NodeType::DataLoader:
            case NodeType::SQLQuery:
            case NodeType::StreamingDataset:
            case NodeType::TimeSeriesCSV:
            case NodeType::ExportSQL:
                return ICON_IO_DATABASE;
            case NodeType::DNNPreprocess:
            case NodeType::FillMissingValues:
                return ICON_IO_SPARKS;
            case NodeType::DataSplit:
            case NodeType::Split:
            case NodeType::TableSplitter:
            case NodeType::HierarchicalCluster:
            case NodeType::DecisionTreeClassifier:
                return ICON_IO_TREE;
            case NodeType::Normalize:
            case NodeType::BatchNorm:
            case NodeType::LayerNorm:
            case NodeType::GroupNorm:
            case NodeType::InstanceNorm:
            case NodeType::SqueezeExcitation:
            case NodeType::DescribeStats:
            case NodeType::FeatureImportanceNode:
                return ICON_IO_STATS_UP;

            // Core Layers
            case NodeType::Dense:
            case NodeType::DNNModelLoad:
            case NodeType::PolicyHead:
            case NodeType::ValueHead:
            case NodeType::QHead:
            case NodeType::PretrainedYOLO:
            case NodeType::PretrainedMobileNet:
            case NodeType::PretrainedOpenPose:
            case NodeType::PretrainedFaceNet:
                return ICON_IO_BRAIN;
            case NodeType::Flatten:
            case NodeType::GroupByAggregate:
            case NodeType::UnionTables:
            case NodeType::RowAppender:
            case NodeType::RandomForestClassifier:
                return ICON_IO_LAYERS;

            // Convolutional Layers
            case NodeType::Conv1D:
            case NodeType::Conv2D:
            case NodeType::Conv3D:
            case NodeType::DepthwiseConv2D:
            case NodeType::PivotTable:
            case NodeType::Unpivot:
            case NodeType::CorrelationMatrix:
            case NodeType::SelectColumns:
            case NodeType::ColumnAppender:
            case NodeType::CrossTabulation:
            case NodeType::ConfusionMatrixNode:
            case NodeType::OneHotEncode:
                return ICON_IO_GRID;

            // Pooling Layers
            case NodeType::MaxPool2D:
            case NodeType::AvgPool2D:
            case NodeType::MaxPool1D:
            case NodeType::AvgPool1D:
            case NodeType::GlobalMaxPool:
            case NodeType::GlobalAvgPool:
            case NodeType::AdaptiveAvgPool:
            case NodeType::Squeeze:
            case NodeType::Unsqueeze:
            case NodeType::TableCropper:
            case NodeType::PCANode:
            case NodeType::TSNENode:
            case NodeType::UMAPNode:
            case NodeType::Reshape:
            case NodeType::View:
            case NodeType::ConvTranspose2D:
            case NodeType::Upsample:
            case NodeType::PixelShuffle:
                return ICON_IO_BOX;

            // Regularization
            case NodeType::Dropout:
            case NodeType::SampleRows:
                return ICON_IO_SHUFFLE;

            // Recurrent Layers
            case NodeType::RNN:
            case NodeType::LSTM:
            case NodeType::GRU:
            case NodeType::TimeDistributed:
                return ICON_IO_REFRESH;
            case NodeType::LengthRegulator:  // token vectors stretched over their frames
                return ICON_IO_ARROW_SEPARATE;
            case NodeType::MonotonicAlignment:  // the best path of characters over frames
                return ICON_IO_PATH_ARROW;
            case NodeType::MelToAudio:
                return ICON_IO_SOUND_HIGH;
            case NodeType::Embedding:
            case NodeType::WordEmbeddings:
            case NodeType::TextTokenizer:
            case NodeType::StringManipulation:
                return ICON_IO_TEXT;
            case NodeType::TextVocabulary:
                return ICON_IO_LIST;
            case NodeType::TextPadding:
                return ICON_IO_ALIGN_LEFT;

            // Attention & Transformer
            case NodeType::MultiHeadAttention:
            case NodeType::CrossAttention:
            case NodeType::LinearAttention:
            case NodeType::RLEnvironment:
            case NodeType::KNNClassifier:
                return ICON_IO_TARGET;
            case NodeType::TransformerEncoder:
            case NodeType::CyxTransformerDecoder:
            case NodeType::TransformerDecoder:
                return ICON_IO_CPU;
            case NodeType::PositionalEncoding:
            case NodeType::ValueCounts:
                return ICON_IO_HASHTAG;

            // Activation Functions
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
                return ICON_IO_FLASH;
            case NodeType::Sigmoid:
            case NodeType::Spectrogram:
            case NodeType::MelSpectrogram:
            case NodeType::MFCC:
            case NodeType::SineWave:
            case NodeType::StepSignal:
            case NodeType::Tanh:
                return ICON_IO_WAVE;
            case NodeType::Softmax:
            case NodeType::GMMCluster:
            case NodeType::NaiveBayesClassifier:
                return ICON_IO_PIE_CHART;

            // Shape Operations
            case NodeType::Permute:
                return ICON_IO_SHUFFLE;

            // Merge Operations
            case NodeType::Concatenate:
            case NodeType::JoinTables:
                return ICON_IO_LINK;
            case NodeType::Add:
                return ICON_IO_PLUS;
            case NodeType::Multiply:
                return ICON_IO_MINUS;
            case NodeType::Average:
            case NodeType::TimeSeriesSegment:
            case NodeType::TimeSeriesWindow:
            case NodeType::TimeSeriesFeatures:
            case NodeType::TimeSeriesSplit:
            case NodeType::SignalScope:
            case NodeType::Plot:
            case NodeType::Dashboard:
            case NodeType::LearningCurvesNode:
            case NodeType::ROCCurveNode:
            case NodeType::PRCurveNode:
            case NodeType::GradientBoostingClassifier:
            case NodeType::LogisticRegressionNode:
            case NodeType::CoxModel:
            case NodeType::CombinePredictions:
            case NodeType::LinearRegressionNode:
            case NodeType::PolynomialRegressionNode:
                return ICON_IO_GRAPH_UP;

            // Output
            case NodeType::Output:
            case NodeType::DataValidator:
                return ICON_IO_CHECK_CIRCLE;

            // Loss Functions
            case NodeType::MSELoss:
            case NodeType::L1Loss:
            case NodeType::SmoothL1Loss:
            case NodeType::HuberLoss:
            case NodeType::MathFormula:
            case NodeType::RegressionMetricsNode:
            case NodeType::PortfolioWeights:
            case NodeType::HypothesisTest:
            case NodeType::ClassificationMetricsNode:
            case NodeType::TestEvaluationNode:
                return ICON_IO_CALCULATOR;
            case NodeType::CrossEntropyLoss:
            case NodeType::BCELoss:
            case NodeType::BCEWithLogits:
            case NodeType::NLLLoss:
            case NodeType::PreferencePairLoss:
            case NodeType::CoxLoss:
            case NodeType::SISDRLoss:
            case NodeType::MultiResolutionStftLoss:
            case NodeType::SoftDiceLoss:
            case NodeType::TverskyLoss:
            case NodeType::JaccardLoss:
                return ICON_IO_SIGMA;

            // Optimizers & Scalers
            case NodeType::SGD:
            case NodeType::Adam:
            case NodeType::AdamW:
            case NodeType::RMSprop:
            case NodeType::Adagrad:
            case NodeType::NAdam:
            case NodeType::StandardScaler:
            case NodeType::MinMaxScaler:
            case NodeType::RobustScaler:
            case NodeType::MaxAbsScaler:
            case NodeType::QuantileTransform:
            case NodeType::PowerTransform:
            case NodeType::SignalSlider:
            case NodeType::Parameter:
                return ICON_IO_SETTINGS;

            // Regularization Nodes
            case NodeType::L1Regularization:
            case NodeType::L2Regularization:
            case NodeType::ElasticNet:
            case NodeType::FilterRows:
            case NodeType::NonMaxSuppression:
            case NodeType::ThresholdFilter:
                return ICON_IO_FILTER;

            // Utility Nodes
            case NodeType::Lambda:
            case NodeType::RuleEngine:
                return ICON_IO_CODE;
            case NodeType::Identity:
                return ICON_IO_MINUS;
            case NodeType::Constant:
            case NodeType::CellExtractor:
            case NodeType::CellUpdater:
            case NodeType::SVMClassifier:
            case NodeType::SVMRegressor:
                return ICON_IO_SQUARE;

            // Signal / Control
            case NodeType::RampSignal:
            case NodeType::ArgMax:
            case NodeType::TopK:
                return ICON_IO_ARROW_UP;

            // Subgraph
            case NodeType::Subgraph:
                return ICON_IO_APPS;

            // DNN Inference Nodes
            case NodeType::DNNDetect:
            case NodeType::DNNFaceDetect:
            case NodeType::PPO:
            case NodeType::SAC:
            case NodeType::TD3:
            case NodeType::DQN:
                return ICON_IO_SEARCH;
            case NodeType::DNNClassify:
            case NodeType::LabelEncoder:
            case NodeType::OrdinalEncoder:
            case NodeType::TargetEncoder:
                return ICON_IO_TAG;
            case NodeType::DNNPoseEstimate:
                return ICON_IO_CUBE;

            // Audio
            case NodeType::AudioAugmentation:
                return ICON_IO_MUSIC;

            // Smart I/O Nodes
            case NodeType::DataInput:
                return ICON_IO_IMPORT;
            case NodeType::DataOutput:
                return ICON_IO_DOWNLOAD;

            // File Formats
            case NodeType::CSVFile:
            case NodeType::TSVFile:
            case NodeType::ExcelFile:
            case NodeType::ExportCSV:
            case NodeType::ExportExcel:
                return ICON_IO_TABLE;
            case NodeType::ParquetFile:
            case NodeType::FeatherFile:
            case NodeType::ArrowIPCFile:
            case NodeType::NumPyFile:
            case NodeType::ExportParquet:
                return ICON_IO_FILE;
            case NodeType::JSONFile:
            case NodeType::ARFFFile:
            case NodeType::ExportJSON:
                return ICON_IO_CODE;
            case NodeType::TXTFile:
            case NodeType::TextCorpusDataset:
                return ICON_IO_FILE;
            case NodeType::RESTAPISource:
                return ICON_IO_SERVER;
            case NodeType::ImageCSVDataset:
            case NodeType::ImageFolderDataset:
            case NodeType::FashionMNISTDataset:
            case NodeType::CIFAR100Dataset:
            case NodeType::QualityAnalyzer:
                return ICON_IO_IMAGE;

            // Data Transform Nodes
            case NodeType::SortRows:
                return ICON_IO_SORT;
            case NodeType::RemoveDuplicateRows:
                return ICON_IO_TRASH;
            case NodeType::RenameColumns:
            case NodeType::RowToColumnNames:
                return ICON_IO_EDIT;

            // ML Algorithms
            case NodeType::KMeansCluster:
            case NodeType::DBSCANCluster:
                return ICON_IO_CIRCLE;
            case NodeType::CrossValidationNode:
                return ICON_IO_COPY;
            case NodeType::OutlierDetector:
                return ICON_IO_BUG;

            case NodeType::PluginCustom:
                return ICON_IO_PLUG;

            case NodeType::Unknown:
                return ICON_IO_NETWORK;
            default: return nullptr;
        }
    }

    // Phosphor Icon pack
    if (pack == IconPack::Phosphor) {
        switch (type) {
            // Data Pipeline
            case NodeType::DataLoader:
            case NodeType::SQLQuery:
            case NodeType::StreamingDataset:
            case NodeType::TimeSeriesCSV:
            case NodeType::ExportSQL:
                return ICON_PH_DATABASE;
            case NodeType::DNNPreprocess:
            case NodeType::FillMissingValues:
                return ICON_PH_MAGIC_WAND;
            case NodeType::DataSplit:
            case NodeType::Split:
            case NodeType::TableSplitter:
            case NodeType::HierarchicalCluster:
            case NodeType::DecisionTreeClassifier:
                return ICON_PH_TREE_STRUCTURE;
            case NodeType::Normalize:
            case NodeType::BatchNorm:
            case NodeType::LayerNorm:
            case NodeType::GroupNorm:
            case NodeType::InstanceNorm:
            case NodeType::SqueezeExcitation:
            case NodeType::DescribeStats:
            case NodeType::FeatureImportanceNode:
                return ICON_PH_CHART_BAR;

            // Core Layers
            case NodeType::Dense:
            case NodeType::DNNModelLoad:
            case NodeType::PolicyHead:
            case NodeType::ValueHead:
            case NodeType::QHead:
            case NodeType::PretrainedYOLO:
            case NodeType::PretrainedMobileNet:
            case NodeType::PretrainedOpenPose:
            case NodeType::PretrainedFaceNet:
                return ICON_PH_BRAIN;
            case NodeType::Flatten:
            case NodeType::GroupByAggregate:
            case NodeType::UnionTables:
            case NodeType::RowAppender:
            case NodeType::RandomForestClassifier:
                return ICON_PH_STACK;

            // Convolutional Layers
            case NodeType::Conv1D:
            case NodeType::Conv2D:
            case NodeType::Conv3D:
            case NodeType::DepthwiseConv2D:
            case NodeType::PivotTable:
            case NodeType::Unpivot:
            case NodeType::CorrelationMatrix:
            case NodeType::SelectColumns:
            case NodeType::ColumnAppender:
            case NodeType::CrossTabulation:
            case NodeType::ConfusionMatrixNode:
            case NodeType::OneHotEncode:
                return ICON_PH_GRID_FOUR;

            // Pooling Layers
            case NodeType::MaxPool2D:
            case NodeType::AvgPool2D:
            case NodeType::MaxPool1D:
            case NodeType::AvgPool1D:
            case NodeType::GlobalMaxPool:
            case NodeType::GlobalAvgPool:
            case NodeType::AdaptiveAvgPool:
            case NodeType::Squeeze:
            case NodeType::Unsqueeze:
            case NodeType::TableCropper:
            case NodeType::PCANode:
            case NodeType::TSNENode:
            case NodeType::UMAPNode:
            case NodeType::Reshape:
            case NodeType::View:
            case NodeType::ConvTranspose2D:
            case NodeType::Upsample:
            case NodeType::PixelShuffle:
                return ICON_PH_CUBE;

            // Regularization
            case NodeType::Dropout:
            case NodeType::SampleRows:
                return ICON_PH_SHUFFLE;

            // Recurrent Layers
            case NodeType::RNN:
            case NodeType::LSTM:
            case NodeType::GRU:
            case NodeType::TimeDistributed:
                return ICON_PH_REPEAT;
            case NodeType::LengthRegulator:  // token vectors stretched over their frames
                return ICON_PH_ARROWS_HORIZONTAL;
            case NodeType::MonotonicAlignment:  // the best path of characters over frames
                return ICON_PH_PATH;
            case NodeType::MelToAudio:
                return ICON_PH_SPEAKER_HIGH;
            case NodeType::Embedding:
            case NodeType::WordEmbeddings:
            case NodeType::TextTokenizer:
            case NodeType::StringManipulation:
                return ICON_PH_TEXT_T;
            case NodeType::TextVocabulary:
                return ICON_PH_LIST;
            case NodeType::TextPadding:
                return ICON_PH_TEXT_ALIGN_LEFT;

            // Attention & Transformer
            case NodeType::MultiHeadAttention:
            case NodeType::CrossAttention:
            case NodeType::LinearAttention:
            case NodeType::RLEnvironment:
            case NodeType::KNNClassifier:
                return ICON_PH_TARGET;
            case NodeType::TransformerEncoder:
            case NodeType::CyxTransformerDecoder:
            case NodeType::TransformerDecoder:
                return ICON_PH_CPU;
            case NodeType::PositionalEncoding:
            case NodeType::ValueCounts:
                return ICON_PH_HASH;

            // Activation Functions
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
                return ICON_PH_LIGHTNING;
            case NodeType::Sigmoid:
            case NodeType::Spectrogram:
            case NodeType::MelSpectrogram:
            case NodeType::MFCC:
            case NodeType::SineWave:
            case NodeType::StepSignal:
            case NodeType::Tanh:
                return ICON_PH_WAVE_SINE;
            case NodeType::Softmax:
            case NodeType::GMMCluster:
            case NodeType::NaiveBayesClassifier:
                return ICON_PH_CHART_PIE;

            // Shape Operations
            case NodeType::Permute:
                return ICON_PH_SHUFFLE;

            // Merge Operations
            case NodeType::Concatenate:
            case NodeType::JoinTables:
                return ICON_PH_LINK;
            case NodeType::Add:
                return ICON_PH_PLUS;
            case NodeType::Multiply:
                return ICON_PH_X;
            case NodeType::Average:
            case NodeType::TimeSeriesSegment:
            case NodeType::TimeSeriesWindow:
            case NodeType::TimeSeriesFeatures:
            case NodeType::TimeSeriesSplit:
            case NodeType::SignalScope:
            case NodeType::Plot:
            case NodeType::Dashboard:
            case NodeType::LearningCurvesNode:
            case NodeType::ROCCurveNode:
            case NodeType::PRCurveNode:
            case NodeType::GradientBoostingClassifier:
            case NodeType::LogisticRegressionNode:
            case NodeType::CoxModel:
            case NodeType::CombinePredictions:
            case NodeType::LinearRegressionNode:
            case NodeType::PolynomialRegressionNode:
                return ICON_PH_CHART_LINE;

            // Output
            case NodeType::Output:
            case NodeType::DataValidator:
                return ICON_PH_CHECK_CIRCLE;

            // Loss Functions
            case NodeType::MSELoss:
            case NodeType::L1Loss:
            case NodeType::SmoothL1Loss:
            case NodeType::HuberLoss:
            case NodeType::MathFormula:
            case NodeType::RegressionMetricsNode:
            case NodeType::PortfolioWeights:
            case NodeType::HypothesisTest:
            case NodeType::ClassificationMetricsNode:
            case NodeType::TestEvaluationNode:
                return ICON_PH_CALCULATOR;
            case NodeType::CrossEntropyLoss:
            case NodeType::BCELoss:
            case NodeType::BCEWithLogits:
            case NodeType::NLLLoss:
            case NodeType::PreferencePairLoss:
            case NodeType::CoxLoss:
            case NodeType::SISDRLoss:
            case NodeType::MultiResolutionStftLoss:
            case NodeType::SoftDiceLoss:
            case NodeType::TverskyLoss:
            case NodeType::JaccardLoss:
                return ICON_PH_SIGMA;

            // Optimizers & Scalers
            case NodeType::SGD:
            case NodeType::Adam:
            case NodeType::AdamW:
            case NodeType::RMSprop:
            case NodeType::Adagrad:
            case NodeType::NAdam:
            case NodeType::StandardScaler:
            case NodeType::MinMaxScaler:
            case NodeType::RobustScaler:
            case NodeType::MaxAbsScaler:
            case NodeType::QuantileTransform:
            case NodeType::PowerTransform:
            case NodeType::SignalSlider:
            case NodeType::Parameter:
                return ICON_PH_GEAR;

            // Regularization Nodes
            case NodeType::L1Regularization:
            case NodeType::L2Regularization:
            case NodeType::ElasticNet:
            case NodeType::FilterRows:
            case NodeType::NonMaxSuppression:
            case NodeType::ThresholdFilter:
                return ICON_PH_FUNNEL;

            // Utility Nodes
            case NodeType::Lambda:
            case NodeType::RuleEngine:
                return ICON_PH_CODE;
            case NodeType::Identity:
                return ICON_PH_EQUALS;
            case NodeType::Constant:
            case NodeType::CellExtractor:
            case NodeType::CellUpdater:
            case NodeType::SVMClassifier:
            case NodeType::SVMRegressor:
                return ICON_PH_SQUARE;

            // Signal / Control
            case NodeType::RampSignal:
            case NodeType::ArgMax:
            case NodeType::TopK:
                return ICON_PH_TREND_UP;

            // Subgraph
            case NodeType::Subgraph:
                return ICON_PH_SQUARES;

            // DNN Inference Nodes
            case NodeType::DNNDetect:
            case NodeType::DNNFaceDetect:
            case NodeType::PPO:
            case NodeType::SAC:
            case NodeType::TD3:
            case NodeType::DQN:
                return ICON_PH_MAGNIFYING_GLASS;
            case NodeType::DNNClassify:
            case NodeType::LabelEncoder:
            case NodeType::OrdinalEncoder:
            case NodeType::TargetEncoder:
                return ICON_PH_TAG;
            case NodeType::DNNPoseEstimate:
                return ICON_PH_ROBOT;

            // Audio
            case NodeType::AudioAugmentation:
                return ICON_PH_MUSIC_NOTE;

            // Smart I/O Nodes
            case NodeType::DataInput:
                return ICON_PH_DOWNLOAD;
            case NodeType::DataOutput:
                return ICON_PH_EXPORT;

            // File Formats
            case NodeType::CSVFile:
            case NodeType::TSVFile:
            case NodeType::ExcelFile:
            case NodeType::ExportCSV:
            case NodeType::ExportExcel:
                return ICON_PH_FILE_XLS;
            case NodeType::ParquetFile:
            case NodeType::FeatherFile:
            case NodeType::ArrowIPCFile:
            case NodeType::NumPyFile:
            case NodeType::ExportParquet:
                return ICON_PH_FILE_TEXT;
            case NodeType::JSONFile:
            case NodeType::ARFFFile:
            case NodeType::ExportJSON:
                return ICON_PH_FILE_CODE;
            case NodeType::TXTFile:
            case NodeType::TextCorpusDataset:
                return ICON_PH_FILE_TEXT;
            case NodeType::RESTAPISource:
                return ICON_PH_SERVER;
            case NodeType::ImageCSVDataset:
            case NodeType::ImageFolderDataset:
            case NodeType::FashionMNISTDataset:
            case NodeType::CIFAR100Dataset:
            case NodeType::QualityAnalyzer:
                return ICON_PH_IMAGE;

            // Data Transform Nodes
            case NodeType::SortRows:
                return ICON_PH_SORT_ASCENDING;
            case NodeType::RemoveDuplicateRows:
                return ICON_PH_TRASH;
            case NodeType::RenameColumns:
            case NodeType::RowToColumnNames:
                return ICON_PH_PENCIL;

            // ML Algorithms
            case NodeType::KMeansCluster:
            case NodeType::DBSCANCluster:
                return ICON_PH_CIRCLE;
            case NodeType::CrossValidationNode:
                return ICON_PH_COPY;
            case NodeType::OutlierDetector:
                return ICON_PH_BUG;

            case NodeType::PluginCustom:
                return ICON_PH_PLUG;

            case NodeType::Unknown:
                return ICON_PH_GRAPH;
            default: return nullptr;
        }
    }

    // Default: FontAwesome icon pack
    switch (type) {
        // Data Pipeline
        case NodeType::DataLoader:
            return ICON_FA_SPINNER;
        case NodeType::DataSplit:
            return ICON_FA_SITEMAP;
        case NodeType::Normalize:
            return ICON_FA_CHART_BAR;
        case NodeType::OneHotEncode:
            return ICON_FA_BORDER_ALL;

        // Core Layers
        case NodeType::Dense:
            return ICON_FA_BRAIN;
        case NodeType::CosineDense:
            return ICON_FA_COMPASS_DRAFTING;
        case NodeType::PairedEmbeddings:
            return ICON_FA_LINK;
        case NodeType::Flatten:
            return ICON_FA_LAYER_GROUP;

        // Convolutional Layers
        case NodeType::Conv1D:
        case NodeType::Conv2D:
        case NodeType::Conv3D:
        case NodeType::DepthwiseConv2D:
            return ICON_FA_TABLE;

        // Pooling Layers
        case NodeType::MaxPool2D:
        case NodeType::AvgPool2D:
        case NodeType::MaxPool1D:
        case NodeType::AvgPool1D:
        case NodeType::GlobalMaxPool:
        case NodeType::GlobalAvgPool:
        case NodeType::AdaptiveAvgPool:
            return ICON_FA_COMPRESS;
        case NodeType::AttentivePool:
            return ICON_FA_CHART_SIMPLE;

        // Normalization Layers
        case NodeType::BatchNorm:
        case NodeType::LayerNorm:
        case NodeType::GroupNorm:
        case NodeType::InstanceNorm:
        case NodeType::SqueezeExcitation:
            return ICON_FA_CHART_BAR;

        // Regularization
        case NodeType::Dropout:
            return ICON_FA_DICE;

        // Recurrent Layers
        case NodeType::RNN:
        case NodeType::LSTM:
        case NodeType::GRU:
        case NodeType::TimeDistributed:
            return ICON_FA_ROTATE;
        case NodeType::LengthRegulator:  // token vectors stretched over their frames
            return ICON_FA_ARROWS_LEFT_RIGHT;
        case NodeType::MonotonicAlignment:  // the best path of characters over frames
            return ICON_FA_ROUTE;
        case NodeType::Embedding:
            return ICON_FA_FONT;

        // Attention & Transformer
        case NodeType::MultiHeadAttention:
        case NodeType::CrossAttention:
        case NodeType::LinearAttention:
            return ICON_FA_BULLSEYE;
        case NodeType::TransformerEncoder:
        case NodeType::CyxTransformerDecoder:
        case NodeType::TransformerDecoder:
            return ICON_FA_MICROCHIP;
        case NodeType::PositionalEncoding:
            return ICON_FA_HASHTAG;

        // Activation Functions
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
            return ICON_FA_BOLT;
        case NodeType::Sigmoid:
            return ICON_FA_SIGNAL;
        case NodeType::Tanh:
            return ICON_FA_WAVE_SQUARE;
        case NodeType::Softmax:
            return ICON_FA_CHART_PIE;

        // Shape Operations
        case NodeType::Reshape:
        case NodeType::View:
            return ICON_FA_EXPAND;
        case NodeType::Permute:
            return ICON_FA_SHUFFLE;
        case NodeType::Squeeze:
        case NodeType::Unsqueeze:
            return ICON_FA_COMPRESS;
        case NodeType::Split:
            return ICON_FA_SITEMAP;

        // Merge Operations
        case NodeType::Concatenate:
            return ICON_FA_LINK;
        case NodeType::Add:
            return ICON_FA_PLUS;
        case NodeType::Multiply:
            return ICON_FA_XMARK;
        case NodeType::Average:
            return ICON_FA_CHART_LINE;

        // Output
        case NodeType::Output:
            return ICON_FA_CIRCLE_CHECK;

        // Loss Functions
        case NodeType::MSELoss:
        case NodeType::L1Loss:
        case NodeType::SmoothL1Loss:
        case NodeType::HuberLoss:
            return ICON_FA_CALCULATOR;
        case NodeType::CrossEntropyLoss:
        case NodeType::BCELoss:
        case NodeType::BCEWithLogits:
        case NodeType::NLLLoss:
        case NodeType::PreferencePairLoss:
        case NodeType::CoxLoss:
        case NodeType::SISDRLoss:
        case NodeType::MultiResolutionStftLoss:
        case NodeType::SoftDiceLoss:
        case NodeType::TverskyLoss:
        case NodeType::JaccardLoss:
            return ICON_FA_SCALE_BALANCED;

        // Optimizers
        case NodeType::SGD:
        case NodeType::Adam:
        case NodeType::AdamW:
        case NodeType::RMSprop:
        case NodeType::Adagrad:
        case NodeType::NAdam:
            return ICON_FA_SLIDERS;

        // Learning Rate Schedulers
        case NodeType::StepLR:
        case NodeType::CosineAnnealing:
        case NodeType::ReduceOnPlateau:
        case NodeType::ExponentialLR:
        case NodeType::WarmupScheduler:
            return ICON_FA_CHART_LINE;

        // Regularization Nodes
        case NodeType::L1Regularization:
        case NodeType::L2Regularization:
        case NodeType::ElasticNet:
            return ICON_FA_SHIELD;

        // Utility Nodes
        case NodeType::Lambda:
            return ICON_FA_CODE;
        case NodeType::Identity:
            return ICON_FA_EQUALS;
        case NodeType::Constant:
            return ICON_FA_CIRCLE;
        case NodeType::Parameter:
            return ICON_FA_GEAR;

        // Signal / Control
        case NodeType::SignalSlider:
            return ICON_FA_SLIDERS;
        case NodeType::SineWave:
            return ICON_FA_WAVE_SQUARE;
        case NodeType::StepSignal:
            return ICON_FA_WAVE_SQUARE;
        case NodeType::RampSignal:
            return ICON_FA_ARROW_TREND_UP;
        case NodeType::SignalScope:
            return ICON_FA_CHART_LINE;

        // Subgraph
        case NodeType::Subgraph:
            return ICON_FA_OBJECT_GROUP;

        // DNN Inference Nodes
        case NodeType::DNNModelLoad:
            return ICON_FA_BRAIN;
        case NodeType::DNNDetect:
        case NodeType::DNNFaceDetect:
            return ICON_FA_CROSSHAIRS;
        case NodeType::DNNClassify:
            return ICON_FA_TAGS;
        case NodeType::DNNPoseEstimate:
            return ICON_FA_USER;
        case NodeType::DNNPreprocess:
            return ICON_FA_WAND_MAGIC_SPARKLES;
        case NodeType::PretrainedYOLO:
        case NodeType::PretrainedMobileNet:
        case NodeType::PretrainedOpenPose:
        case NodeType::PretrainedFaceNet:
            return ICON_FA_BRAIN;
        case NodeType::NonMaxSuppression:
        case NodeType::ThresholdFilter:
            return ICON_FA_FILTER;
        case NodeType::ArgMax:
        case NodeType::TopK:
            return ICON_FA_ARROW_UP;

        // Text Processing
        case NodeType::WordEmbeddings:
        case NodeType::TextTokenizer:
            return ICON_FA_FONT;
        case NodeType::TextVocabulary:
            return ICON_FA_BOOK;
        case NodeType::TextPadding:
            return ICON_FA_ALIGN_LEFT;
        case NodeType::NERSequenceBuilder:
        case NodeType::NERTagVocabulary:
        case NodeType::SequenceTagOutput:
            return ICON_FA_TAG;
        case NodeType::TokenVocabulary:
        case NodeType::POSVocabulary:
            return ICON_FA_BOOK;
        case NodeType::PairDatasetBuilder:
        case NodeType::TripletDatasetBuilder:
            return ICON_FA_CODE_BRANCH;
        case NodeType::ContrastiveLoss:
        case NodeType::CosineEmbeddingLoss:
        case NodeType::TripletLoss:
        case NodeType::AngularMarginLoss:
        case NodeType::MatchingPairsLoss:
            return ICON_FA_SCALE_BALANCED;
        case NodeType::PairMetrics:
            return ICON_FA_USER_GROUP;
        case NodeType::RetrievalMetrics:
        case NodeType::PairScoreOutput:
            return ICON_FA_CHART_LINE;
        case NodeType::EmbeddingOutput:
            return ICON_FA_CUBE;

        // Upsampling
        case NodeType::ConvTranspose2D:
        case NodeType::Upsample:
        case NodeType::PixelShuffle:
            return ICON_FA_EXPAND;

        // Time-Series
        case NodeType::TimeSeriesSegment:
        case NodeType::TimeSeriesWindow:
        case NodeType::TimeSeriesFeatures:
        case NodeType::TimeSeriesSplit:
        case NodeType::SeasonalNaive:
            return ICON_FA_CHART_LINE;

        // Audio
        case NodeType::AudioAugmentation:
            return ICON_FA_MUSIC;
        case NodeType::Spectrogram:
        case NodeType::MelSpectrogram:
        case NodeType::MFCC:
            return ICON_FA_WAVE_SQUARE;
        case NodeType::MelToAudio:
            return ICON_FA_VOLUME_HIGH;

        // RL
        case NodeType::RLEnvironment:
            return ICON_FA_BULLSEYE;
        case NodeType::TaskObservations:
            return ICON_FA_EYE;
        case NodeType::TaskRewards:
            return ICON_FA_TROPHY;
        case NodeType::TaskEnds:
            return ICON_FA_STOP;
        case NodeType::TaskStart:
            return ICON_FA_ROTATE_LEFT;
        case NodeType::TaskActions:
            return ICON_FA_GEARS;
        case NodeType::PolicyHead:
        case NodeType::ValueHead:
        case NodeType::QHead:
            return ICON_FA_BRAIN;
        case NodeType::PPO:
        case NodeType::SAC:
        case NodeType::TD3:
        case NodeType::DQN:
            return ICON_FA_CROSSHAIRS;

        // Smart I/O Nodes
        case NodeType::DataInput:
            return ICON_FA_FILE_IMPORT;
        case NodeType::DataOutput:
            return ICON_FA_FILE_EXPORT;
        case NodeType::DataConvert:
            return ICON_FA_RIGHT_LEFT;

        // Legacy Data Source Nodes (File Formats)
        case NodeType::CSVFile:
        case NodeType::TSVFile:
        case NodeType::ExcelFile:
            return ICON_FA_FILE_EXCEL;
        case NodeType::SQLQuery:
            return ICON_FA_DATABASE;
        case NodeType::ParquetFile:
        case NodeType::FeatherFile:
        case NodeType::ArrowIPCFile:
        case NodeType::NumPyFile:
            return ICON_FA_FILE_LINES;
        case NodeType::JSONFile:
        case NodeType::ARFFFile:
            return ICON_FA_FILE_CODE;
        case NodeType::TXTFile:
        case NodeType::TextCorpusDataset:
            return ICON_FA_FILE_LINES;
        case NodeType::RESTAPISource:
            return ICON_FA_GLOBE;
        case NodeType::ImageCSVDataset:
        case NodeType::ImageFolderDataset:
        case NodeType::FashionMNISTDataset:
        case NodeType::CIFAR100Dataset:
            return ICON_FA_IMAGES;
        case NodeType::StreamingDataset:
        case NodeType::TimeSeriesCSV:
            return ICON_FA_DATABASE;

        // Data Transform Nodes
        case NodeType::FilterRows:
            return ICON_FA_FILTER;
        case NodeType::SelectColumns:
            return ICON_FA_TABLE_COLUMNS;
        case NodeType::JoinTables:
            return ICON_FA_CODE_BRANCH;
        case NodeType::GroupByAggregate:
            return ICON_FA_LAYER_GROUP;
        case NodeType::SortRows:
            return ICON_FA_SORT;
        case NodeType::FillMissingValues:
            return ICON_FA_WAND_MAGIC_SPARKLES;
        case NodeType::RemoveDuplicateRows:
            return ICON_FA_TRASH;
        case NodeType::PivotTable:
        case NodeType::Unpivot:
            return ICON_FA_TABLE;
        case NodeType::UnionTables:
        case NodeType::RowAppender:
            return ICON_FA_LAYER_GROUP;
        case NodeType::RenameColumns:
            return ICON_FA_PEN;

        // Analytics Nodes
        case NodeType::DescribeStats:
            return ICON_FA_CHART_BAR;
        case NodeType::Plot:
            return ICON_FA_CHART_LINE;
        case NodeType::Dashboard:
            return ICON_FA_TABLE_COLUMNS;
        case NodeType::SampleRows:
            return ICON_FA_DICE;
        case NodeType::CorrelationMatrix:
            return ICON_FA_TABLE;
        case NodeType::ValueCounts:
            return ICON_FA_HASHTAG;
        case NodeType::CrossTabulation:
            return ICON_FA_TH;

        // Data Export Nodes
        case NodeType::ExportCSV:
        case NodeType::ExportExcel:
            return ICON_FA_FILE_EXCEL;
        case NodeType::ExportParquet:
            return ICON_FA_FILE_LINES;
        case NodeType::ExportSQL:
            return ICON_FA_DATABASE;
        case NodeType::ExportJSON:
            return ICON_FA_FILE_CODE;

        // KNIME-Style Table Manipulation Nodes
        case NodeType::RowToColumnNames:
            return ICON_FA_BARS;
        case NodeType::TableSplitter:
            return ICON_FA_SITEMAP;
        case NodeType::CellExtractor:
        case NodeType::CellUpdater:
            return ICON_FA_SQUARE;
        case NodeType::TableCropper:
            return ICON_FA_COMPRESS;
        case NodeType::ColumnAppender:
            return ICON_FA_TABLE_COLUMNS;
        case NodeType::StringManipulation:
            return ICON_FA_FONT;
        case NodeType::MathFormula:
            return ICON_FA_CALCULATOR;
        case NodeType::RuleEngine:
            return ICON_FA_CODE;

        // Machine Learning Algorithms - Clustering
        case NodeType::KMeansCluster:
            return ICON_FA_CIRCLE_NODES;
        case NodeType::DBSCANCluster:
            return ICON_FA_CIRCLE_NODES;
        case NodeType::HierarchicalCluster:
            return ICON_FA_SITEMAP;
        case NodeType::GMMCluster:
            return ICON_FA_CHART_PIE;

        // Machine Learning - Dimensionality Reduction
        case NodeType::PCANode:
        case NodeType::TSNENode:
        case NodeType::UMAPNode:
            return ICON_FA_COMPRESS;

        // Machine Learning - Classification
        case NodeType::DecisionTreeClassifier:
            return ICON_FA_SITEMAP;
        case NodeType::RandomForestClassifier:
            return ICON_FA_CUBES;
        case NodeType::GradientBoostingClassifier:
            return ICON_FA_CHART_LINE;
        case NodeType::TreeModelPredictor:
        case NodeType::ClassicModelPredictor:
            return ICON_FA_FILE_IMPORT;
        case NodeType::SVMClassifier:
        case NodeType::SVMRegressor:
            return ICON_FA_SQUARE;
        case NodeType::KNNClassifier:
            return ICON_FA_BULLSEYE;
        case NodeType::NaiveBayesClassifier:
            return ICON_FA_CHART_PIE;
        case NodeType::LogisticRegressionNode:
        case NodeType::CoxModel:
        case NodeType::CombinePredictions:
        case NodeType::LinearRegressionNode:
        case NodeType::PolynomialRegressionNode:
            return ICON_FA_CHART_LINE;

        // Model Evaluation Nodes
        case NodeType::ConfusionMatrixNode:
            return ICON_FA_TH;
        case NodeType::ROCCurveNode:
        case NodeType::PRCurveNode:
            return ICON_FA_CHART_LINE;
        case NodeType::LearningCurvesNode:
            return ICON_FA_CHART_LINE;
        case NodeType::FeatureImportanceNode:
            return ICON_FA_CHART_BAR;
        case NodeType::CrossValidationNode:
            return ICON_FA_COPY;
        case NodeType::RegressionMetricsNode:
        case NodeType::PortfolioWeights:
        case NodeType::HypothesisTest:
        case NodeType::ClassificationMetricsNode:
        case NodeType::TestEvaluationNode:
            return ICON_FA_CALCULATOR;

        // Data Preprocessing Nodes
        case NodeType::StandardScaler:
        case NodeType::MinMaxScaler:
        case NodeType::RobustScaler:
        case NodeType::MaxAbsScaler:
        case NodeType::QuantileTransform:
        case NodeType::PowerTransform:
            return ICON_FA_SLIDERS;
        case NodeType::LabelEncoder:
        case NodeType::OrdinalEncoder:
        case NodeType::TargetEncoder:
            return ICON_FA_TAGS;

        // Advanced Preprocessing
        case NodeType::OutlierDetector:
            return ICON_FA_BUG;
        case NodeType::QualityAnalyzer:
            return ICON_FA_IMAGES;
        case NodeType::DataValidator:
            return ICON_FA_CHECK;

        case NodeType::PluginCustom:
            return ICON_FA_PLUG;

        case NodeType::Unknown:
            return ICON_FA_CIRCLE_NODES;
        default: return nullptr;
    }
}

constexpr const char* MappedIcon(IconPack pack, NodeType type) {
    if (const auto* glyph = DirectIcon(pack, type)) return glyph;
    return DirectIcon(pack, IconFamily(type));
}

constexpr bool CoversCatalog(IconPack pack) {
    for (int i = 0; i < static_cast<int>(NodeType::Unknown); ++i) {
        const char* glyph = MappedIcon(pack, static_cast<NodeType>(i));
        if (!glyph || !*glyph) return false;
    }
    return true;
}
static_assert(CoversCatalog(IconPack::FontAwesome));
static_assert(CoversCatalog(IconPack::Tabler));
static_assert(CoversCatalog(IconPack::Remix));
static_assert(CoversCatalog(IconPack::Lucide));
static_assert(CoversCatalog(IconPack::Iconoir));
static_assert(CoversCatalog(IconPack::Phosphor));
} // namespace

const char* NodeIconFor(IconPack pack, NodeType type) {
    const auto* glyph = MappedIcon(pack, type);
    return glyph ? glyph : DirectIcon(pack, NodeType::Unknown);
}

} // namespace gui
