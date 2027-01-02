// SPDX-License-Identifier: Apache-2.0
// Part of the CyxWiz plugin SDK (see cmake/sdk/NOTICE).
#pragma once

// The graph data model: node and pin types and the saved node/link records.
// GUI-free, so the training core (graph compiler, model builder, executors)
// can use it without the editor; gui/node_editor.h includes it (TOFIX118 P2).
// Numeric NodeType values are persisted in .cyxgraph files: append only.

#include <cstddef>
#include <map>
#include <string>
#include <vector>

namespace gui {

// Node category for organization and UI display
enum class NodeCategory {
    // Data I/O (Read & Write)
    DataSources,      // CSV, SQL, HDF5, API + Export CSV, Parquet, SQL, JSON
    Database,         // PostgreSQL, MySQL, SQLite, MongoDB (nodes can't run yet)
    CloudStorage,     // AWS S3, Azure Blob, Google Cloud (nodes can't run yet)
    DataTransform,    // Filter, Join, GroupBy, Sort, etc.

    // Analytics & Visualization
    Analytics,        // Stats, Visualize, Sample, Correlation
    Visualization,    // Plot and Dashboard

    // ML Layers
    Layers,           // Dense, Conv2D, LSTM, etc. (ML layers)
    Activation,       // ReLU, Sigmoid, Softmax, etc.
    Pooling,          // MaxPool, AvgPool, etc.
    Normalization,    // BatchNorm, LayerNorm, etc.
    Attention,        // MultiHeadAttention, Transformer, etc.
    Recurrent,        // RNN, LSTM, GRU, etc.
    ShapeOps,         // Reshape, Permute, Squeeze, etc.
    MergeOps,         // Concatenate, Add, Multiply, etc.
    Upsampling,       // ConvTranspose, Upsample, PixelShuffle

    // Training & Models
    Training,         // Optimizer, Loss, LR Scheduler
    Regularization,   // L1, L2, Dropout
    ModelIO,          // Model Reader/Writer, Checkpoints (nodes can't run yet)
    MLServices,       // AutoML, MLflow (nodes can't run yet)
    Explainability,   // SHAP, LIME (nodes can't run yet)

    // Data Processing
    Preprocessing,    // Normalize, Scale, Encode (existing nodes)
    DataPipeline,     // DataLoader, DataSplit, image and text steps
    TextProcessing,   // Tokenizer, Vocabulary, Padding
    TimeSeries,       // Window, Features, Split
    Audio,            // Spectrogram, MelSpectrogram, MFCC
    JsonXml,          // JSON Path, XML Reader (nodes can't run yet)

    // Specialized
    DNN,              // Pre-trained models, detection, pose
    RL,               // Environment, Policy Head, Value Head, PPO
    BigData,          // Spark, Dask, Ray, Kafka (nodes can't run yet)

    // Workflow & UI
    Workflow,         // Loop, IF Switch, Try/Catch (nodes can't run yet; Subgraph is made from other nodes)
    Widgets,          // Interactive inputs (nodes can't run yet)
    Reporting,        // PDF, HTML Reports (nodes can't run yet)
    Utility,          // Lambda, Identity, Constant
    Signal,           // Sliders, Sine, Scope (for simulation)

    Plugin,           // Plugin-defined custom nodes
    LanguageTraining, // Language policy and reward training
    Unknown           // Fallback
};

// Node types for ML model building
enum class NodeType {
    // ===== Core Layers =====
    Dense,

    // Convolutional Layers
    Conv1D,
    Conv2D,
    Conv3D,
    DepthwiseConv2D,

    // Pooling Layers
    MaxPool2D,
    AvgPool2D,
    GlobalMaxPool,
    GlobalAvgPool,
    AdaptiveAvgPool,

    // Normalization Layers
    BatchNorm,
    LayerNorm,
    GroupNorm,
    InstanceNorm,

    // Regularization
    Dropout,
    Flatten,

    // ===== Recurrent Layers =====
    RNN,
    LSTM,
    GRU,
    Bidirectional,      // Retired (LSTM/GRU/RNN's bidirectional setting
                        // replaced it): the slot stays so later ids do not
                        // move; a saved graph with one fails to load.
    TimeDistributed,
    Embedding,

    // ===== Attention & Transformer =====
    MultiHeadAttention,
    SelfAttention,      // Retired (Multi-Head Attention replaced it): the slot
                        // stays so later ids do not move; a saved graph with
                        // one fails to load.
    CrossAttention,
    LinearAttention,      // O(n) linear attention (Performer/Linear Transformer)
    TransformerEncoder,
    TransformerDecoder,
    PositionalEncoding,

    // ===== Activation Functions =====
    ReLU,
    LeakyReLU,
    PReLU,
    ELU,
    SELU,
    GELU,
    Swish,
    Mish,
    Sigmoid,
    Tanh,
    Softmax,

    // ===== Shape Operations =====
    Reshape,
    Permute,
    Squeeze,
    Unsqueeze,
    View,
    Split,

    // ===== Merge Operations =====
    Concatenate,
    Add,
    Multiply,
    Average,

    // ===== Tensor Reductions =====
    TensorSum,
    TensorMean,
    TensorMax,
    TensorMin,
    TensorProd,
    TensorVar,
    TensorStd,

    // ===== Tensor Broadcast / Unary Math =====
    TensorBroadcastTo,
    TensorExpand,
    TensorPow,
    TensorSqrt,
    TensorExp,
    TensorLog,
    TensorAbs,
    TensorSign,
    TensorClip,

    // ===== Tensor Linalg / Masks =====
    TensorDot,
    TensorBatchMatMul,
    TensorCompare,
    TensorLogicalMask,
    TensorIndexSelect,

    // ===== Output =====
    Output,

    // ===== Loss Functions =====
    MSELoss,
    CrossEntropyLoss,
    BCELoss,
    BCEWithLogits,
    L1Loss,
    SmoothL1Loss,
    HuberLoss,
    NLLLoss,

    // ===== Optimizers =====
    SGD,
    Adam,
    AdamW,
    RMSprop,
    Adagrad,
    NAdam,

    // ===== Learning Rate Schedulers =====
    StepLR,
    CosineAnnealing,
    ReduceOnPlateau,
    ExponentialLR,
    WarmupScheduler,

    // ===== Regularization Nodes =====
    L1Regularization,
    L2Regularization,
    ElasticNet,

    // ===== Utility Nodes =====
    Lambda,
    Identity,
    Constant,
    Parameter,

    // ===== Signal / Control Nodes =====
    SignalSlider,       // Interactive slider outputting scalar value
    SineWave,           // Sine wave generator (amplitude, frequency, phase)
    StepSignal,         // Step function (0 before t, value after t)
    RampSignal,         // Linear ramp from start to end value
    SignalScope,        // Real-time signal plotter (input visualization)

    // ===== Data Pipeline Nodes =====
    DatasetInput,       // Retired 2026-03-26 (replaced by DataInput); kept so later type numbers stay
    DataLoader,         // Batch iterator with shuffle/drop_last
    Augmentation,  // Retired (the image transform nodes and Augmentation Preset replaced it): the slot stays so later ids
                   // do not move; a saved graph with one fails to load.
    DataSplit,          // Train/val/test splitter
    TensorReshape,      // Retired (the Reshape node replaced it): the slot stays
                        // so later ids do not move; a saved graph with one
                        // fails to load with a message naming Reshape.
    Normalize,          // Normalize values (mean/std, domain-aware)
    OneHotEncode,       // Label encoding

    // ===== Image Transform Nodes =====
    // Single-responsibility preprocessing nodes for image data. Each
    // handles one transform. The graph compiler extracts them in order
    // and builds an ImageTransformPipeline passed to the image batcher.
    Resize,             // Resize image to target width/height
    CenterCrop,         // Crop from center to target size
    RandomCrop,         // Random crop (augmentation)
    HorizontalFlip,     // Random horizontal flip (augmentation)
    VerticalFlip,       // Random vertical flip (augmentation)
    ImageRotate,        // Random rotation by angle (augmentation)
    ColorJitter,        // Random brightness/contrast/saturation/hue
    ImageGaussianBlur,  // Gaussian blur with kernel size + sigma
    Grayscale,          // Convert to single-channel grayscale

    // ===== Composite Nodes =====
    Subgraph,           // Encapsulated subgraph (collapsible)

    // ===== DNN Inference Nodes =====
    DNNModelLoad,       // Load pre-trained DNN model
    DNNDetect,          // Object detection (YOLO, SSD)
    DNNClassify,        // Image classification
    DNNPoseEstimate,    // Pose estimation (OpenPose)
    DNNFaceDetect,      // Face detection
    DNNPreprocess,      // DNN preprocessing pipeline

    // Pre-trained Model Shortcuts
    PretrainedYOLO,     // YOLOv4 with default config
    PretrainedMobileNet,// MobileNet classifier
    PretrainedOpenPose, // OpenPose body estimation
    PretrainedFaceNet,  // Face detector

    // Post-processing Nodes
    NonMaxSuppression,  // NMS for detections
    ArgMax,             // Classification argmax
    TopK,               // Top-K predictions
    ThresholdFilter,    // Filter by confidence

    // ===== Text Processing Nodes =====
    TextCleanNode,      // Clean one text column
    TextTokenizer,      // Tokenize text -> integer sequences
    TextVocabulary,     // Manage word<->index vocabulary
    TextPadding,        // Pad/truncate sequences to fixed length

    // ===== Upsampling Layers =====
    ConvTranspose2D,    // Learnable transposed convolution
    Upsample,           // Nearest/bilinear interpolation upsampling
    PixelShuffle,       // Sub-pixel convolution rearrangement

    // ===== Time-Series Nodes =====
    TimeSeriesWindow,   // Sliding window for sequential data
    TimeSeriesFeatures, // Lag, rolling, differencing features
    TimeSeriesLag,      // Add lag columns for one numeric time-series column
    TimeSeriesSplit,    // Chronological train/val/test split
    LogTransform,       // log1p stabilization for exponential growth
    Differencing,       // Subtract lagged values to remove trend/seasonality

    // ===== Audio Processing Nodes =====
    AudioInput,         // Retired (Data Input loads audio): the slot stays so later ids do
                        // not move; a saved graph with one fails to load.
    Spectrogram,        // Compute spectrogram from waveform
    MelSpectrogram,     // Compute mel-spectrogram
    MFCC,               // Extract MFCC features
    AudioAugmentation,  // Training gain, noise at an SNR, frequency and time masks

    // ===== Retired RL nodes (TOFIX195 S4.3) =====
    // Environment, Policy Head, Value Head and PPO (appended below) replaced
    // them: the slots stay so later ids do not move; a saved graph with one
    // fails to load.
    GymEnvironment,
    ReplayBufferNode,
    PolicyNetwork,
    ValueNetwork,
    RLTraining,

    // ===== Smart I/O Nodes (Unified - replaces individual format nodes) =====
    DataInput,          // Universal data input with smart dialog (auto-detects format)
    DataOutput,         // Universal data export with smart dialog (supports all formats)
    DeployToNodeEditorNode, // Mark a dataset ready for Node Editor deployment
    DataConvert,        // Convert datasets between supported file formats

    // ===== Legacy Data Source Nodes (kept for compatibility) =====
    CSVFile,            // Load CSV file into Arrow table
    SQLQuery,           // Execute SQL query, return Arrow table
    HDF5Dataset,        // Retired (Data Input loads HDF5): the slot stays so later ids
                        // do not move; a saved graph with one fails to load.
    ParquetFile,        // Load Parquet file into Arrow
    JSONFile,           // Load JSON file into Arrow
    ExcelFile,          // Load Excel file into Arrow
    RESTAPISource,      // Fetch data from REST API

    // Additional I/O formats (supported by engine)
    TSVFile,            // Load TSV file into Arrow
    TXTFile,            // Load plain text file
    ImageCSVDataset,    // Images folder + CSV labels
    StreamingDataset,   // Stream large datasets
    ARFFFile,           // Weka ARFF format
    FashionMNISTDataset,// Fashion-MNIST dataset
    CIFAR100Dataset,    // CIFAR-100 dataset

    // Additional I/O formats (Arrow, NumPy, Domain-specific)
    FeatherFile,        // Apache Arrow Feather format
    ArrowIPCFile,       // Arrow IPC binary format
    NumPyFile,          // NumPy .npy/.npz files
    AudioFolderDataset, // Retired (Data Input loads a folder of recordings): the slot stays;
                        // a saved graph with one fails to load.
    TimeSeriesCSV,      // Time series CSV with windowing
    TextCorpusDataset,  // Text corpus for NLP

    // ===== Data Transform Nodes =====
    FilterRows,         // Filter rows by SQL WHERE condition
    SelectColumns,      // Select specific columns
    JoinTables,         // Join two datasets (inner/left/right/outer)
    GroupByAggregate,   // Group by columns with aggregations
    SortRows,           // Sort rows by columns (ascending/descending)
    FillMissingValues,  // Handle missing values (mean/median/mode/constant)
    RemoveDuplicateRows,// Remove duplicate rows
    PivotTable,         // Pivot wide to long or long to wide
    UnionTables,        // Stack multiple datasets (UNION ALL)
    RenameColumns,      // Rename columns

    // ===== Analytics Nodes =====
    DescribeStats,      // Compute statistical summary (count, mean, std, etc.)
    VisualizeData,      // Create plots (scatter, bar, line, histogram)
    SampleRows,         // Sample random rows from dataset
    CorrelationMatrix,  // Compute correlation matrix
    ValueCounts,        // Count unique values per column
    CrossTabulation,    // Cross-tabulation (contingency table)

    // ===== Data Export Nodes =====
    ExportCSV,          // Export dataset to CSV
    ExportParquet,      // Export dataset to Parquet
    ExportSQL,          // Write dataset to SQL database
    ExportJSON,         // Export dataset to JSON
    ExportExcel,        // Export dataset to Excel (.xlsx)

    // ===== KNIME-Style Table Manipulation Nodes =====
    RowToColumnNames,   // Promote a row to column headers
    TableSplitter,      // Split table at specified row
    CellExtractor,      // Extract value from specific cell
    CellUpdater,        // Update value in specific cell
    TableCropper,       // Crop table to specified dimensions
    ColumnAppender,     // Append columns from multiple tables
    RowAppender,        // Append rows from multiple tables (alias for UnionTables)
    Unpivot,            // Unpivot wide to long format
    StringManipulation, // String operations (replace, trim, upper, lower)
    MathFormula,        // Apply math formula to columns
    RuleEngine,         // Apply if-then-else rules to create/modify columns

    // ===== Machine Learning Algorithms =====
    // Clustering
    KMeansCluster,      // K-Means clustering algorithm
    DBSCANCluster,      // DBSCAN density-based clustering
    HierarchicalCluster,// Hierarchical/Agglomerative clustering
    GMMCluster,         // Gaussian Mixture Model clustering

    // Dimensionality Reduction
    PCANode,            // Principal Component Analysis
    TSNENode,           // t-SNE visualization
    UMAPNode,           // UMAP dimensionality reduction

    // Classification
    DecisionTreeClassifier,  // Decision Tree classifier
    RandomForestClassifier,  // Random Forest ensemble
    GradientBoostingClassifier, // Gradient Boosted Trees
    SVMClassifier,      // Support Vector Machine classifier
    KNNClassifier,      // K-Nearest Neighbors classifier
    NaiveBayesClassifier, // Naive Bayes classifier
    LogisticRegressionNode, // Logistic Regression

    // Regression
    LinearRegressionNode,   // Linear Regression
    PolynomialRegressionNode, // Polynomial Regression
    SVMRegressor,       // Support Vector Regression

    // ===== Model Evaluation Nodes =====
    ConfusionMatrixNode,    // Confusion matrix visualization
    ROCCurveNode,       // ROC curve and AUC computation
    PRCurveNode,        // Precision-Recall curve
    LearningCurvesNode, // Training/validation learning curves
    FeatureImportanceNode, // Feature importance analysis
    CrossValidationNode,   // K-Fold cross-validation
    RegressionMetricsNode,  // Regression metrics (MSE, RMSE, MAE, R²)

    // ===== Data Preprocessing Nodes =====
    StandardScaler,     // Z-score standardization (mean=0, std=1)
    MinMaxScaler,       // Min-Max scaling to [0,1]
    RobustScaler,       // Robust scaling using median/IQR
    LabelEncoder,       // Encode categorical labels as integers
    OrdinalEncoder,     // Encode ordinal categories
    TargetEncoder,      // Target-based encoding
    BinningNode,        // Bin continuous numeric columns
    PolynomialFeaturesNode, // Generate polynomial features for one numeric column
    // (TrainTestSplit removed — use DataSplit, which supports 3-way train/val/test)

    // ===== Advanced Preprocessing Nodes =====
    OutlierDetector,    // Detect/remove outliers (IQR, Z-score, Isolation Forest)
    ImagePreprocessor,  // Retired (Resize and Normalize replaced it): the slot stays so later ids
                        // do not move; a saved graph with one fails to load.
    QualityAnalyzer,    // Image quality filtering (blur, brightness, contrast)
    DataValidator,      // Schema validation and data quality checks

    // ===== Dataset Source Nodes =====
    ImageFolderDataset, // Load images from folder with class labels
    MNISTDataset,       // Load MNIST handwritten digits dataset
    CIFAR10Dataset,     // Load CIFAR-10 image classification dataset
    HuggingFaceDataset, // Retired (removed, no replacement; Data Input loads the files): the slot
                        // stays so later ids do not move; a saved graph with one fails to load.
    KaggleDataset,      // Retired (Data Input downloads from Kaggle itself): the slot stays so later
                        // ids do not move; a saved graph with one fails to load.

    // ===== Advanced Augmentation Nodes =====
    AugmentationPreset, // Predefined augmentation pipelines (ImageNet, CIFAR, Medical, Self-Supervised)
    GeometricTransform,  // Retired (Random Crop, Image Rotate and the flips replaced it): the slot stays so later ids
                         // do not move; a saved graph with one fails to load.
    ColorTransform,  // Retired (Color Jitter replaced it): the slot stays so later ids
                     // do not move; a saved graph with one fails to load.
    MorphologyTransform,// Morphological operations (dilate, erode, blur, sharpen, edge)
    AdvancedAugment,    // Advanced augmentation (Cutout, MixUp, CutMix, RandAugment, AutoAugment)

    // ===== Signal Processing Nodes =====
    FFTNode,            // Fast Fourier Transform
    IFFTNode,           // Inverse FFT
    FilterDesigner,     // Design FIR/IIR filters
    Convolution1D,      // 1D signal convolution
    WaveletTransform,   // Discrete Wavelet Transform

    // ===== Text Analytics Nodes =====
    TFIDFVectorizer,    // TF-IDF text vectorization
    CountVectorizer,    // Bag-of-words vectorization
    WordEmbeddings,     // Word embeddings (Word2Vec, GloVe)
    SentimentAnalyzer,  // Sentiment analysis
    NamedEntityRecognizer, // NER extraction

    // ===== Utility Nodes =====
    CalculatorNode,     // Math expression calculator
    UnitConverter,      // Unit conversion utility
    RegexTester,        // Regular expression tester
    JSONPathExtractor,  // Extract data using JSONPath
    DataProfiler,       // Comprehensive data profiling


    // ===== Retired linear algebra templates (TOFIX129 D9) =====
    // Never implemented (no executor); Tools > Linear Algebra factors and
    // solves matrices, and the Truncated SVD, Whitening, Linear Solve and
    // Linear Projection steps (appended below) bring linear algebra into a
    // graph. The slots stay so the numeric ids of the types after them do
    // not move; nothing registers or creates these.
    SVDNode,
    QRDecomposition,
    CholeskyDecomposition,
    EigenDecomposition,
    MatrixCalculator,

    // ===== Time Series Analysis Nodes =====
    TimeSeriesDecomposition, // Trend/Seasonal/Residual decomposition
    ACFNode,            // Autocorrelation function
    PACFNode,           // Partial autocorrelation function
    StationarityTest,   // ADF/KPSS stationarity tests
    SeasonalityDetector,// Detect seasonal patterns
    ARIMAForecaster,    // ARIMA time series forecasting
    ExponentialSmoothing, // Holt-Winters forecasting

    // ===== Statistics Nodes =====
    HypothesisTest,     // t-test, ANOVA, Chi-Square
    DistributionFitter, // Fit probability distributions

    // ===== Retired interpretation templates (TOFIX129 D11) =====
    // Never implemented (no executor); the Model window's Explain tab shows
    // Grad-CAM, saliency and Integrated Gradients of the trained model. The
    // slots stay so the numeric ids of the types after them do not move;
    // nothing registers or creates these.
    GradCAMNode,
    SaliencyMapNode,

    // ===== Retired optimization templates (TOFIX129 D10) =====
    // Never implemented (no executor); Tools > Optimization and Calculus
    // minimizes, integrates and differentiates typed formulas and solves
    // programs, and the Portfolio Weights step (appended below) brings a
    // program into a graph. The slots stay so the numeric ids of the types
    // after them do not move; nothing registers or creates these.
    GradientDescentViz,
    ConvexityAnalyzer,
    LPSolver,
    QPSolver,
    NumericalDifferentiation,
    NumericalIntegration,

    // ===== Retired text templates (TOFIX129 D8) =====
    // Never implemented (no executor, not addable); Data Studio's Explore >
    // Text counts words and the TextTokenizer tokenizes. The slots stay so
    // the numeric ids of the types after them do not move; nothing
    // registers or creates these.
    WordFrequencyNode,
    TokenizerNode,

    // ===== Retired plot node types (TOFIX134 P2) =====
    // Replaced by the single Plot node (appended below): its window picks the
    // plot type. The slots stay so the numeric ids of the types after them
    // do not move; nothing registers or creates these, and a saved graph
    // that has one fails to load with a message naming the Plot node.
    // Basic 2D Plots
    LinePlot,           // Line plot (plot())
    ScatterPlot,        // Scatter plot (scatter())
    BarChart,           // Bar chart (bar/barh)
    Histogram,          // Histogram distribution (hist())
    PieChart,           // Pie chart (pie())
    AreaPlot,           // Filled area plot (fill_between())

    // Advanced 2D Plots
    BoxPlot,            // Box plot statistics (boxplot())
    ViolinPlot,         // Violin plot distribution (violinplot())
    ErrorBarPlot,       // Error bar plot (errorbar())
    StepPlot,           // Step plot (step())
    HexbinPlot,         // Hexagonal binning (hexbin())

    // Heatmaps & Matrices
    Heatmap,            // Heatmap visualization
    ContourPlot,        // Contour plot (contour/contourf())
    Imshow,             // Image display (imshow())

    // 3D Plots
    Plot3D,             // 3D line plot
    Scatter3D,          // 3D scatter plot
    SurfacePlot,        // 3D surface plot
    WireframePlot,      // 3D wireframe plot

    // Specialized Plots
    PolarPlot,          // Polar coordinate plot
    QuiverPlot,         // Vector field plot (quiver())
    StreamPlot,         // Streamline plot (streamplot())
    SpectrogramPlot,    // Spectrogram visualization
    NetworkGraph,       // Network/graph visualization

    // Plugin-defined nodes (sentinel — actual type resolved via string lookup)
    PluginCustom,

    // ===== Sequence Tagging / NER Contract Nodes =====
    // Appended to preserve existing serialized numeric NodeType ids.
    NERSequenceBuilder, // Build word/POS/tag sequence samples
    TokenVocabulary,    // Token id vocabulary for sequence tagging
    POSVocabulary,      // Optional POS id vocabulary for sequence tagging
    NERTagVocabulary,   // BIO tag vocabulary for sequence tagging
    SequenceTagOutput,  // Decode/export token-level tag predictions

    // ===== Metric Learning Contract Nodes =====
    // Appended to preserve existing serialized numeric NodeType ids.
    PairDatasetBuilder,     // Build aligned pair samples for metric learning
    TripletDatasetBuilder,  // Build anchor/positive/negative samples
    SharedEncoder,          // Retired (metric-learning losses run the model
                            // once over the stacked batch): the slot stays
                            // so later ids do not move; a saved graph with
                            // one fails to load.
    SiameseBranch,          // Retired with Shared Encoder: the slot stays so
                            // later ids do not move; a saved graph with one
                            // fails to load.
    ContrastiveLoss,        // Contrastive pair loss contract
    CosineEmbeddingLoss,    // Cosine embedding pair loss contract
    TripletLoss,            // Triplet loss contract
    PairMetrics,            // Pair distance metric output
    RetrievalMetrics,       // Embedding retrieval metric output
    EmbeddingOutput,        // Embedding inference output
    PairScoreOutput,        // Pair score inference output

    // ===== Appended Training Loss Nodes =====
    FocalLoss,          // Class-imbalance-aware focal cross-entropy loss
    SoftDiceLoss,       // Soft Dice probability-mask loss
    TverskyLoss,        // Tversky probability-mask loss
    JaccardLoss,        // Jaccard/IoU probability-mask loss
    ClassificationMetricsNode, // Classification accuracy/precision/recall/F1 metrics

    // ===== Appended Classic ML Inference Nodes =====
    TreeModelPredictor, // Apply a saved tree-family model artifact

    // ===== Appended Time-Series Baseline Nodes =====
    // Appended to preserve existing serialized numeric NodeType ids.
    SeasonalNaive,      // Repeat the latest seasonal cycle over future horizons
    TimeSeriesSegment,  // Validate timestamps and assign gap-safe segment IDs

    // ===== Appended Classical Regression Inference Node =====
    // Appended to preserve existing serialized numeric NodeType ids.
    RegressionModelPredictor, // Apply a fitted linear/polynomial artifact

    // ===== Appended Data Studio Check step (TOFIX101 package E) =====
    // Appended to preserve existing serialized numeric NodeType ids.
    RowCountCheck,      // Pass through; stop the run when a row count is wrong

    // ===== Appended Plot node (TOFIX134 P2) =====
    // Appended to preserve existing serialized numeric NodeType ids.
    Plot,               // Chart of the data at this point (one input, no output)

    // ===== Appended Dashboard node (TOFIX134 P3) =====
    Dashboard,          // Dashboard of the data at this point (one input, no output)

    // ===== Appended Classic Model Predictor (TOFIX145) =====
    ClassicModelPredictor, // Apply a fitted classic ML model (Model input or saved file)

    // ===== Appended Test Evaluation (TOFIX157) =====
    TestEvaluationNode, // A kept test's results: metrics, confusion, per class, worst rows

    // ===== Appended scaling and transforms (TOFIX129 D2) =====
    MaxAbsScaler,       // x / max |x| (keeps zeros)
    QuantileTransform,  // through each column's quantiles onto uniform or normal
    PowerTransform,     // Box-Cox / Yeo-Johnson

    // ===== Appended OpenCV image steps (TOFIX178 1.3f) =====
    // Done once when the images are prepared, on the CPU workers.
    ImageContrast,      // CLAHE
    ImageDenoise,       // non-local means
    ImageSharpen,       // unsharp mask
    ImageEdges,         // Canny / Sobel / Laplacian / Scharr: one channel
    ImageSmooth,        // box / median / bilateral
    ImageWarp,          // four corners, three points, log-polar, linear-polar
    ImagePyramid,       // down, up or one level of detail

    // ===== Appended augmentation steps (TOFIX178 1.6b) =====
    // Drawn again for every training batch, on the device.
    RandomResizedCrop,  // a random box of the image resized to the output size
    RandomAffine,       // random rotation, shift, scale and shear
    RandomPerspective,  // corners moved inwards at random
    GaussianNoise,      // N(mean, sigma) added to every pixel
    RandomGrayscale,    // gray in the same channels, at random

    // ===== Appended linear algebra steps (TOFIX129 D9) =====
    // Fitted on the Train rows, on the device (linear_algebra_operators.h).
    TruncatedSVD,       // the k strongest directions of the uncentred columns (LSA)
    Whitening,          // PCA or ZCA whitening: decorrelated, unit variance
    LinearSolve,        // A x = b from table columns (b from a second table or the same)
    LinearProjection,   // every row times a matrix from a second table

    // ===== Appended optimization step (TOFIX129 D10) =====
    PortfolioWeights,   // the least risky mix of assets from a returns table (a convex QP)

    // ===== Appended reinforcement learning (TOFIX195 S4.3) =====
    RLEnvironment,      // N copies of an environment from the environment registry
    PolicyHead,         // Ends the policy layers: output layer sized from the environment, action distribution
    ValueHead,          // Ends the value layers: one output, the expected return
    PPO,                // Proximal Policy Optimization over an environment, a policy and a value network

    // ===== Appended classic image filters (TOFIX178 1.10) =====
    // Done once when the images are prepared, on the CPU workers.
    ImageFilter,        // a typed kernel or a classic one (cv::filter2D)
    ImageGabor,         // a bank of oriented kernels, one channel each

    // ===== Appended activations =====
    Hardswish,          // x * relu6(x + 3) / 6 (torch.nn.Hardswish)

    // ===== Appended layers =====
    SqueezeExcitation,  // each channel of a feature map scaled by a learned gate (SE block)
    Hardsigmoid,        // relu6(x + 3) / 6 (torch.nn.Hardsigmoid)
    ReLU6,              // min(max(x, 0), 6) (torch.nn.ReLU6)

    // ===== Appended off-policy reinforcement learning (TOFIX216) =====
    QHead,              // Ends the Q layers: the value of an action in a state (DQN: one per choice)
    SAC,                // Soft Actor-Critic over an environment, a policy and twin Q networks
    TD3,                // Twin Delayed DDPG over an environment, a deterministic policy and twin Q networks
    DQN,                // Deep Q-Network over an environment with a choice of actions and one Q network

    // ===== Appended Cyx blocks (TOFIX124) =====
    CyxTransformerDecoder,  // TransformerDecoder whose block can run `repeat` times with one set of weights

    // A task put together in the graph: each of the five nodes below holds a list
    // of terms and feeds one of the Environment node's task pins. What a term
    // means is the plugin's (ITaskProvider); the Engine keeps the terms and hands
    // them over.

    // ===== Appended task nodes (TOFIX257 part B) =====
    TaskObservations,   // what the policy observes
    TaskRewards,        // what a step's reward is the sum of
    TaskEnds,           // what ends an episode
    TaskStart,          // how an episode starts
    TaskActions,        // how the policy's actions reach the motors

    // ===== Appended 1-D pools (TOFIX251 251.10b) =====
    MaxPool1D,          // torch MaxPool1d inside a Conv1D section
    AvgPool1D,          // torch AvgPool1d inside a Conv1D section

    // ===== Appended preference loss =====
    PreferencePairLoss, // DPO on chosen/rejected token windows against a frozen reference model

    // ===== Appended speech layer (TOFIX251 251.16) =====
    LengthRegulator,    // token vectors repeated by their durations in frames (FastSpeech)

    // ===== Appended time-to-event loss (TOFIX269 269.1) =====
    CoxLoss,            // Cox partial likelihood (Breslow ties) over the batch: time + event targets

    // ===== Appended speech aligner (TOFIX251 251.16a) =====
    MonotonicAlignment, // each token's frames along the most likely monotonic path (Glow-TTS / VITS MAS)

    // ===== Appended classic time-to-event model (TOFIX269 269.2) =====
    CoxModel,           // penalised Cox proportional hazards fit (Newton-Raphson): risk, coefficients, Model

    // ===== Appended speech output (TOFIX251 251.18) =====
    MelToAudio,         // the model's Mel frames into sound (Griffin-Lim), in Speak only

    // ===== Appended speech pitch (TOFIX251 251.20b) =====
    Pitch,              // the recordings' pitch per Mel frame, normalized, and which frames are voiced
    DurationAverage,    // a value per frame averaged over each character's frames (FastPitch)
    KaldiFilterbank,    // audio features: log mel energies as Kaldi computes them
    Chroma,             // audio features: how much of each note of the octave a frame holds
    VoiceActivity,      // the recordings without their silence, before a clip is cut from them

    // ===== Appended noise removal (TOFIX251 251.21d) =====
    ApplyMask,               // the noisy sound's spectrum times the model's mask, back to sound
    SISDRLoss,               // minus the scale-invariant signal to distortion ratio, in dB
    MultiResolutionStftLoss, // how far two sounds' spectrograms are apart, at three window lengths

    // ===== Appended speaker layers (TOFIX251 251.21e) =====
    AttentivePool,        // each channel's mean and spread over time, weighed by a learned attention
    CosineDense,          // scale x how well the input's direction fits each class; the scale's one place
    AngularMarginLoss,    // cross entropy where the right class must win by an angle (ArcFace, AAM-softmax)

    // ===== Appended prediction blend (TOFIX274 274.4a) =====
    CombinePredictions,   // several prediction columns blended into one: rank average or mean, an SQL step

    // Appended optimizers. Keep all earlier serialized node IDs stable.
    Adadelta,
    LAMB,
    Lion,
    Adamax,
    RAdam,
    Adafactor,
    Muon,
    ASGD,
    Rprop,
    LARS,

    // Built-in language training workflows (TOFIX286). Append only.
    LanguagePrompts,
    LanguagePolicy,
    LanguageReference,
    LanguageScorer,
    LanguageRollouts,
    LanguageAdam,
    LanguagePPO,
    LanguageGRPO,
    LanguagePairs,
    LanguageFitReward,
    LanguageOutput,

    // ===== Appended matching pairs (TOFIX222) =====
    PairedEmbeddings,     // the end of two encoders: both sides at length 1, with the learned scale (CLIP, SigLIP)
    MatchingPairsLoss,    // which rows of the batch belong together, every row against every other

    // ===== Appended recording level (TOFIX222) =====
    EvenLevel,            // every recording brought to one level, before a clip is cut from it

    // Special sentinel value
    Unknown
};

constexpr bool IsLanguageTrainingNode(NodeType type) {
    return type >= NodeType::LanguagePrompts && type <= NodeType::LanguageOutput;
}

// The task nodes, in the order of the Environment node's task pins (and of
// the task document's groups); -1: not a task node.
inline int TaskNodeGroup(NodeType type) {
    switch (type) {
    case NodeType::TaskObservations: return 0;
    case NodeType::TaskRewards: return 1;
    case NodeType::TaskEnds: return 2;
    case NodeType::TaskStart: return 3;
    case NodeType::TaskActions: return 4;
    default: return -1;
    }
}

// The decoder-only transformer block nodes: Transformer Decoder and Cyx
// Transformer Decoder (the same block plus repeat and step_signal, TOFIX124).
inline bool IsDecoderBlockNode(NodeType type) {
    return type == NodeType::TransformerDecoder || type == NodeType::CyxTransformerDecoder;
}

// Attribute for node pins (inputs/outputs)
enum class PinType {
    Tensor,      // General tensor data
    Labels,      // Label tensor (for classification)
    Parameters,  // Model parameters
    Loss,        // Loss value
    Optimizer,   // Optimizer state
    Dataset,     // Dataset handle reference
    Environment, // Environment copies (RL Environment -> PPO)
    State,       // Fitted values (a scaler's mean and scale) from a node that fits to a copy that applies them
    Task         // A task node's terms (Observations, Rewards ... -> RL Environment)
    // Note: Shape is metadata (node parameter), not a data flow type
};

// Pin capacity constants for variadic connections
constexpr int PIN_UNLIMITED = -1;  // No limit on connections
constexpr int PIN_SINGLE = 1;      // Standard single connection

// What a pin carries, in words: the canvas pin tooltip, the Info panel and
// the Nodes panel's tooltip say the same thing.
inline const char* PinTypeName(PinType type) {
    switch (type) {
    case PinType::Tensor: return "Tensor";
    case PinType::Labels: return "Labels";
    case PinType::Parameters: return "Parameters";
    case PinType::Loss: return "Loss";
    case PinType::Optimizer: return "Optimizer";
    case PinType::Dataset: return "Dataset";
    case PinType::Environment: return "Environment";
    case PinType::State: return "State";
    case PinType::Task: return "Task terms";
    }
    return "Unknown";
}

// Node pin structure
struct NodePin {
    int id = 0;
    PinType type = PinType::Tensor;
    std::string name{};
    bool is_input = false;  // true = input pin, false = output pin

    // Hover tooltip text — what does this pin carry, where does it
    // come from, what should connect to it. Empty string = no extra
    // tooltip line (the generic name/type/connection-count tooltip
    // still renders). Author this on the data-chain pins so users
    // know "Labels here is the y in (X, y) ground truth, sourced
    // from the DataInput's label_column setting" without having to
    // read the source.
    std::string description{};

    // Variadic pin support - enables multiple connections to a single pin
    bool is_variadic = false;        // True for pins accepting multiple connections
    int min_connections = 0;         // Minimum required connections (0 = optional)
    int max_connections = PIN_SINGLE; // Maximum allowed (-1 = unlimited)

    // Visual indicators
    bool is_required = true;         // Visual indicator for required pins
};

// Visual node structure
struct MLNode {
    int id;
    NodeType type;
    NodeCategory category;  // Category for UI organization
    std::string name;
    std::string description;  // KNIME-style: bound text displayed below node, moves with node
    std::vector<NodePin> inputs;
    std::vector<NodePin> outputs;

    // Node-specific parameters (e.g., units for Dense layer)
    std::map<std::string, std::string> parameters;

    // Position for pattern insertion (optional - set by InstantiatePattern)
    float initial_pos_x = 0.0f;
    float initial_pos_y = 0.0f;
    bool has_initial_position = false;  // True if position should be applied when inserting

    // Dynamic pins (for plugin nodes like MuJoCo Plant that change pins based on parameters)
    bool has_dynamic_pins = false;
    std::string dynamic_pin_trigger;     // Parameter name that triggers pin rebuild
    std::string resolved_config;         // Last resolved config value (to detect changes)

    // Extension nodes (NodeType::PluginCustom, TOFIX125): the identity is the
    // type id, never the display name.
    std::string extension_type_id;       // "<provider_id>:<TypeName>"
    std::string extension_version;       // node contract version it was created with
    std::string extension_content_hash;  // code it was last built against
    bool extension_missing = false;      // the extension is not registered
    // What differs between the saved node and the installed extension
    // (version, code, pins); empty when nothing does. Not saved.
    std::string extension_load_note;
};

inline bool IsGeneratedDenseName(const std::string& name) {
    constexpr const char* prefix = "Dense (";
    constexpr size_t prefix_length = 7;
    if (name.size() <= prefix_length + 1 ||
        name.compare(0, prefix_length, prefix) != 0 ||
        name.back() != ')') {
        return false;
    }

    for (size_t index = prefix_length; index + 1 < name.size(); ++index) {
        if (name[index] < '0' || name[index] > '9') {
            return false;
        }
    }
    return true;
}

inline std::string EffectiveNodeName(const MLNode& node) {
    if (node.type != NodeType::Dense || !IsGeneratedDenseName(node.name)) {
        return node.name;
    }

    const auto units = node.parameters.find("units");
    if (units == node.parameters.end() || units->second.empty()) {
        return node.name;
    }
    for (const char character : units->second) {
        if (character < '0' || character > '9') {
            return node.name;
        }
    }
    return "Dense (" + units->second + ")";
}

inline void RefreshGeneratedNodeName(MLNode& node) {
    if (IsGeneratedDenseName(node.name)) {
        node.name = EffectiveNodeName(node);
    }
}

// Connection/Link types for visual differentiation
enum class LinkType {
    TensorFlow,         // Standard data flow (default)
    ResidualSkip,       // Residual/Skip connection (additive)
    DenseSkip,          // DenseNet-style skip (concatenative)
    AttentionFlow,      // Attention Q/K/V connections
    GradientFlow,       // Gradient backprop (for visualization)
    ParameterFlow,      // Parameter updates
    LossFlow            // Loss to optimizer
};

// Connection between nodes
struct NodeLink {
    int id;
    int from_node;
    int from_pin;
    int to_node;
    int to_pin;
    LinkType type = LinkType::TensorFlow;  // Connection type for visual styling
};

// Subgraph data for encapsulated node groups
struct SubgraphData {
    int subgraph_node_id;                    // ID of the parent subgraph node
    std::vector<MLNode> internal_nodes;      // Nodes inside the subgraph
    std::vector<NodeLink> internal_links;    // Links between internal nodes
    std::vector<int> input_pin_mappings;     // External input pin -> internal node pin
    std::vector<int> output_pin_mappings;    // Internal node pin -> external output pin
    bool expanded = false;                   // Whether subgraph is expanded (visible)
};

}  // namespace gui
