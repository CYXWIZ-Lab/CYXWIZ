#pragma once

// Undefine Windows macros that conflict with our method names
#ifdef CreateDialog
#undef CreateDialog
#endif
#ifdef CreateDialogA
#undef CreateDialogA
#endif
#ifdef CreateDialogW
#undef CreateDialogW
#endif

#include "../core/weight_report_presentation.h"
#include "../core/cloud_source_presentation.h"
#include "../core/plain_text_source.h"
#include "../core/audio_input_presentation.h"
#include <string>
#include <map>
#include <functional>
#include <memory>
#include <atomic>
#include <mutex>
#include <cstdint>
#include <chrono>
#include <vector>
#include <optional>
#include <imgui.h>
#include "node_editor.h"
#include "data_loader_generation_tab.h"
#include "data_input_capabilities.h"
#include "data_preview_page_cache.h"
#include "data_preview_table_renderer.h"
#include "hdf5_source_inspector.h"
#include "hdf5_loaded_source_verifier.h"
#include "hdf5_apply_loader.h"
#include "loaders/data_loader.h"
#include "../core/data_convert_service.h"
#include "../core/data_convert_task.h"
#include "../core/data_preview_service.h"
#include "../core/filter_condition.h"
#include "../core/dataset_partitions.h"
#include "../core/training_parameter_contract.h"

namespace cyxwiz {
class ProfileView;
class ImageGalleryView;
}

namespace gui {

/**
 * NodeConfigDialog - Base class for KNIME-style node configuration dialogs
 */
class NodeConfigDialog {
public:
    NodeConfigDialog(const std::string& title, MLNode* node);
    virtual ~NodeConfigDialog() = default;

    bool Render();
    void Open();
    void Close();
    bool IsOpen() const { return is_open_; }

    virtual void Apply() = 0;
    virtual void Reset() = 0;
    virtual ImVec2 GetDefaultSize() const { return ImVec2(600, 500); }

    // Subclasses return true while a long-running async operation is in
    // flight (e.g. an async data load). The base Render() greys out OK
    // and Apply while busy so the user can't fire two concurrent loads.
    // Cancel stays enabled regardless.
    virtual bool IsBusy() const { return false; }
    virtual bool CanApply() const { return true; }
    // Why OK and Apply are off (busy, or CanApply false), or nullptr while
    // they are on; shown on hover.
    virtual const char* ApplyBlockedReason() const;
    // What OK and Apply do besides saving the settings, or nullptr; shown on
    // hover while they are on.
    virtual const char* ApplyTip() const { return nullptr; }
    // True for a dialog that sets has_changes_ on every edit: Apply then
    // stays off while nothing changed.
    virtual bool TracksChanges() const { return false; }
    // False for dialogs that draw their own actions (the SQL Workbench):
    // the base then gives RenderContent the whole window, with no OK /
    // Cancel / Apply row.
    virtual bool UsesStandardButtons() const { return true; }

    // Optional graph context. Properties.cpp sets this right after
    // constructing a dialog so visualization / inspection dialogs can
    // walk upstream pins to auto-populate dataset hints. Most dialogs
    // ignore it. Stored as a raw pointer — the NodeEditor outlives the
    // Properties panel.
    void SetNodeEditor(NodeEditor* editor) { node_editor_ = editor; }
    // The node moved (the editor's node list grew) or is gone (nullptr).
    void RebindNode(MLNode* node) { node_ = node; }

protected:
    virtual void RenderContent() = 0;
    // The row under the content: Cancel, Apply, then OK in the Engine's
    // buttons. A dialog with its own footer overrides both; should_close asks
    // Render to close.
    virtual float FooterHeight() const;
    virtual void RenderFooter(bool& should_close);
    virtual void OnClose() {}
    void ValidationMessage(const std::string& message, bool is_error = true);

    std::string title_;
    MLNode* node_;
    NodeEditor* node_editor_ = nullptr;  // Optional, set by Properties.
    bool is_open_ = false;
    bool first_open_ = true;
    int current_tab_ = 0;
    bool has_changes_ = false;
    std::map<std::string, std::string> original_params_;
    // A successful Apply is kept: Cancel afterwards undoes only the edits
    // made since (it used to put back the parameters from before the Apply,
    // "Not loaded", while the data it loaded stayed registered).
    void CommitApplied() {
        if (node_) original_params_ = node_->parameters;
    }
};

/**
 * TokenizerDialog - Configuration dialog for text preprocessing nodes
 */
class TokenizerDialog : public NodeConfigDialog {
public:
    TokenizerDialog(MLNode* node);
    void Apply() override;
    void Reset() override;
    ImVec2 GetDefaultSize() const override { return ImVec2(780, 620); }

protected:
    void RenderContent() override;

private:
    // Tabs (board 4): Words, Vocabulary, Length, Try it.
    void RenderWordsTab();
    void RenderBpeOptions();
    void RenderVocabularyCard();
    void RenderVocabularyTab();
    void RenderLengthTab();
    void RenderTryItTab();
    void RunTryIt();
    void ClearTryIt();
    bool TracksChanges() const override { return true; }
    void LoadFromNode();
    // A tokenizer with no columns set takes the text and label columns of
    // the Data Input before it (TOFIX129 B-8), once, when first drawn.
    void TakeColumnsFromInput();
    bool columns_from_input_checked_ = false;
    bool BuildVocabularyFile();
    bool InspectVocabularyFile();
    bool IsTokenizerNode() const;
    bool IsVocabularyNode() const;
    bool IsPaddingNode() const;

    int tokenizer_type_ = 1;
    int token_output_mode_ = 0;
    std::string bpe_initial_unit_;
    std::string bpe_piece_policy_;
    char document_id_col_[128] = "document_id";
    char split_col_[128] = "split";
    char target_text_col_[128] = "";
    char rejected_text_col_[128] = "";
    const char* ApplyBlockedReason() const override;
    char token_ids_col_[128] = "token_ids";
    int max_length_ = 256;
    int max_vocab_size_ = 10000;
    int min_word_freq_ = 2;
    int pad_value_ = 0;
    bool lowercase_ = true;
    bool padding_ = true;
    bool truncation_ = true;
    bool vocab_build_if_missing_ = false;
    char text_col_[128] = "text";
    char label_col_[128] = "";
    char vocab_file_[260] = "";
    char source_csv_[512] = "";
    char sample_text_[1024] = "Hello world! This is a sample text for tokenization preview.";
    std::vector<std::string> preview_tokens_;
    std::vector<int> preview_token_ids_;
    std::string preview_decoded_text_;
    bool preview_roundtrip_ok_ = false;
    bool preview_has_roundtrip_ = false;
    std::string status_message_;
    bool status_is_error_ = false;
    std::string try_message_;
    bool try_is_error_ = false;
    // The vocabulary card's facts, read once per file.
    std::string vocab_card_path_;
    bool vocab_card_found_ = false;
    size_t vocab_card_entries_ = 0;
    size_t vocab_card_broken_ = 0;
};

/**
 * FilterDialog - the Row Filter: the condition as rows (gui/filter_dialog.cpp)
 */
class FilterDialog : public NodeConfigDialog {
public:
    FilterDialog(MLNode* node);
    void Apply() override;
    void Reset() override;
    ImVec2 GetDefaultSize() const override { return ImVec2(780, 440); }
    bool TracksChanges() const override { return true; }
    bool CanApply() const override;
    const char* ApplyBlockedReason() const override;

protected:
    void RenderContent() override;

private:
    struct Column {
        std::string name;
        cyxwiz::FilterValueKind kind;
    };
    void LoadFromNode();
    void RefreshColumns();
    const Column* FindColumn(const std::string& name) const;
    std::string Problem() const;  // why the condition cannot run, or empty
    void RenderRows();
    void RenderWrittenCondition();

    std::vector<cyxwiz::FilterRow> rows_;
    std::vector<Column> columns_;  // the input's comparable columns, once it has run
    size_t other_columns_ = 0;     // columns a filter cannot compare (dates, lists)
    std::string input_name_;
    std::string last_run_;  // "3,888 of 53,043 rows pass (last run)."
    double columns_time_ = -1.0;
    // The saved condition does not fit rows (brackets): edit it as text.
    bool written_ = false;
    std::string written_text_;
    mutable std::string blocked_reason_;
};

/**
 * DataInputDialog - loads a file or folder for the graph: a table (CSV,
 * Parquet, Feather, Arrow, ZIP text documents, HDF5 inspection), text, a
 * token-tagging table, a time series, an image folder or an audio folder.
 * Databases come in through Data Studio's SQL Workbench.
 */
class DataInputDialog : public NodeConfigDialog {
    friend struct CloudLifetimeTestAccess;
public:
    DataInputDialog(MLNode* node);
    ~DataInputDialog() override;  // profile_view_ and image_preview_ are complete in data_input_dialog_profile.cpp
    void Apply() override;
    void Reset() override;
    ImVec2 GetDefaultSize() const override { return ImVec2(1120, 760); }
    bool IsBusy() const override {
        return is_loading_async_ || hdf5_loaded_source_.Busy() || hdf5_apply_.Busy();
    }
    bool CanApply() const override {
        if (HubSourceChosen()) return false;
        if (CloudSourceChosen()) return cloud_can_apply_;
        return !IsHdf5Source() || !hdf5_inspector_.Selection().data_path.empty();
    }
    const char* ApplyBlockedReason() const override {
        if (IsBusy()) return "Wait for the load to finish";
        if (HubSourceChosen()) return HubApplyBlocked();
        if (CloudSourceChosen()) return cloud_can_apply_ ? nullptr : cloud_apply_blocked_reason_.c_str();
        if (IsHdf5Source() && hdf5_inspector_.Selection().data_path.empty())
            return "Choose the dataset to load in the HDF5 hierarchy";
        return nullptr;
    }
    const char* ApplyTip() const override;  // data_input_dialog_hub_source.cpp
    // Train loads a Data Input a reopened project has not loaded through a
    // dialog it never shows (the same Apply as OK): the load's result is
    // taken here each frame, as RenderContent does for a shown dialog.
    void PollLoad() {
        PollAsyncLoadResult();
        PollHdf5Apply();
    }
    const std::string& LoadMessage() const { return apply_status_message_; }

protected:
    void RenderContent() override;
    void OnClose() override;

private:
    using ImageLayout = gui::data_input::ImageLayout;
    using AudioLayout = gui::data_input::AudioLayout;
    using TextLayout = gui::data_input::TextLayout;

    // FileCategory lives in cyxwiz::loaders now so the dialog and the
    // loader module share a single definition. Aliased here so existing
    // unqualified `FileCategory::Tabular` usages throughout the dialog
    // .cpp keep compiling unchanged.
    using FileCategory = cyxwiz::loaders::FileCategory;

    // Main tab renderers
    void RenderFileSource();
    void RenderOptionsPanel();
    void RenderPreviewPanel();
    // The data strip above the tabs: source, load state, facts (B-2).
    void RenderDataStrip();
    // Rows and columns tab: the column choice, then the row limits.
    void RenderRowsAndColumnsTab();

    // File source sub-renderers
    // Source tab (B-10): one file-or-folder field; a folder's files say what
    // it is; a file's rows get a use (table, text, token tagging, time series).
    void SetSource(const std::string& path);
    void RescanFolder();
    void RenderFormatOptions();
    void RenderTimeColumn();
    void RenderLabelColumn();
    void RenderEventColumn();
    void RenderTextColumns();
    void RenderImageLabels();
    void RenderImageClassNames();
    void RenderAudioLoading();
    void RenderDatasetRoleNote();
    // A Text file (TOFIX248, data_input_dialog_text_cut.cpp): one UTF-8 text,
    // or the one file in a ZIP, cut into document_id, split, text rows. The
    // Result line reads the file on a worker with the reader Train uses.
    bool IsTextFileSource() const { return detected_type_ == 9; }
    void UseAsTextFile();
    void RenderTextFileOptions();
    void RenderTextCut();
    void PollTextSummary();
    void CancelTextSummary();
    void RefreshZipFiles();
    cyxwiz::PlainTextOptions TextCutOptions() const;
    std::string TextSummaryKey() const;
    int64_t text_max_chars_ = 0;
    int64_t text_piece_chars_ = 2000;
    int text_split_idx_ = 0;
    bool text_replace_invalid_ = false;
    std::vector<std::string> zip_files_;
    std::string zip_files_of_;
    std::string zip_files_error_;
    struct TextSummaryState {
        std::atomic<bool> done{false};
        std::atomic<bool> stop{false};  // the settings changed, or the dialog closed
        std::string key;
        cyxwiz::PlainTextSummary summary;
        std::string error;
    };
    std::shared_ptr<TextSummaryState> text_summary_state_;
    uint64_t text_summary_task_id_ = 0;
    std::string text_summary_key_;  // what text_summary_ was made from
    cyxwiz::PlainTextSummary text_summary_;
    std::string text_summary_error_;
    char source_buf_[512] = {};
    bool format_options_open_ = false;
    // Where the source is chosen: the switch above the file field.
    enum class SourceKind { ThisComputer, CyxCloud, Hub };
    SourceKind source_kind_ = SourceKind::ThisComputer;
    void RenderSourceChoice();
    // Kaggle and Hugging Face (TOFIX268, data_input_dialog_hub_source.cpp): the
    // files are downloaded into the project, then this node reads them as files
    // of this computer. hub_ is empty in a dialog that is never shown.
    struct HubState;
    std::shared_ptr<HubState> hub_;
    bool HubSourceChosen() const { return source_kind_ == SourceKind::Hub; }
    static const char* HubApplyBlocked();
    std::string HubProviderName() const;  // "" while it is not chosen
    bool HubDownloading() const;
    void PollHubSource();
    void RenderHubSource();
    // A download that ended while another source is chosen: it takes the files
    // only when the user says so
    void RenderHubOffer();
    void TakeHubFiles();
    // Where the source on this computer was downloaded from: its From line, and
    // the settings that Apply writes on the node
    void RefreshHubOrigin(bool look_again);
    void RenderHubOrigin();
    void WriteHubOrigin();
    // The same source once more, with every choice kept: its content is new
    void ReadSourceAgain();
    // The saved column and label choice, once the columns are known
    void RestoreColumnChoices();
    // CyxCloud source (TOFIX164 slice 4b, data_input_dialog_cloud_source.cpp):
    // the account's datasets and the chosen dataset's files (listed on
    // threads, polled each frame), what the node's cloud_* parameters
    // remember, and whether Apply may run.
    bool CloudSourceChosen() const;
    void RenderCloudSource();
    void RefreshCloudDatasets();
    void RefreshCloudFiles(const std::string& dataset_id);
    void PollCloudLists();
    void CheckCloudAccount();
    cyxwiz::cloud_source_view::Input CloudInput() const;
    void ApplyCloudSource();
    struct CloudListTask;
    std::shared_ptr<CloudListTask> cloud_datasets_task_;
    std::shared_ptr<CloudListTask> cloud_files_task_;
    bool cloud_listed_ = false;
    std::string cloud_account_;  // whose lists these are; empty: nobody is signed in
    std::vector<cyxwiz::cloud_source_view::DatasetRow> cloud_datasets_;  // drawn as they are
    std::string cloud_left_out_;  // that the list does not hold all datasets
    std::vector<cyxwiz::cloud_source_view::FileIn> cloud_files_;
    std::string cloud_files_of_;
    std::string cloud_datasets_error_;
    std::string cloud_missing_id_, cloud_missing_;  // a dataset that could not be listed, and why
    std::string cloud_files_error_;
    std::string cloud_selected_dataset_;
    std::string cloud_selected_file_;
    cyxwiz::cloud_source_view::Remembered cloud_remembered_;
    bool cloud_can_apply_ = false;
    std::string cloud_apply_blocked_reason_;
    data_input::FolderScan folder_scan_;
    std::string folder_scan_path_;
    bool IsHdf5Source() const;
    void SyncHdf5InspectorSource();
    void RestoreOriginalHdf5Source();
    Hdf5SourceInspector hdf5_inspector_;
    Hdf5LoadedSourceVerifier hdf5_loaded_source_;
    std::map<std::string, std::string> hdf5_restore_parameters_;
    void BeginHdf5LoadedSourceVerification();
    void PollHdf5LoadedSourceVerification();
    // Apply of an HDF5 source (data_input_dialog_hdf5_apply.cpp, TOFIX189).
    Hdf5ApplyLoader hdf5_apply_;
    std::map<std::string, std::string> hdf5_apply_parameters_;  // the node's settings when it started
    std::string hdf5_previous_dataset_name_;
    void BeginHdf5Apply();
    void PollHdf5Apply();
    bool BuildHdf5RestoreRequest(cyxwiz::Hdf5RegisteredSourceRequest& request,
                               std::string& error) const;
    std::string hdf5_source_path_;
    std::string hdf5_source_project_root_;
    std::string hdf5_source_graph_directory_;
    std::string hdf5_source_launch_directory_;
    std::string hdf5_source_resolved_path_;
    // Sequence (token tagging): a tabular file carrying the tagging contract
    // (data_input_dialog_sequence.cpp, TOFIX112).
    void LoadSequenceSettings();
    void RenderSequenceColumns();
    void RenderSequenceSummary();
    void ApplySequenceSettings();
    // Paired speech: a table file of recordings with their text, the fifth
    // use (data_input_dialog_paired_speech.cpp, mockup M2). The audio loader
    // reads it; the words are audio_input_presentation's.
    void RenderPairedSpeech();
    void RenderPairedSpeechPreview();
    // The file's start as the pickers read it, again only when the file or
    // its delimiter, header or quote change.
    const cyxwiz::PairedSpeechHead& PairedHead();
    // The loaded set's recordings (a copy, with its manifest) and, beside
    // them, what they were read with (paired_loaded_); null: none.
    std::shared_ptr<const cyxwiz::AudioManifest> PairedManifest();
    // A load's result is taken (loaded, failed or stopped): the file's start,
    // the loaded set and its words are read again on the next frame.
    void ForgetPairedView();
    // The loaded set's words (checks, facts, vocabulary, speakers, parts, Mel
    // frames, rows), read with what it was read with; null: no paired set loaded.
    struct PairedViewCache;
    const PairedViewCache* PairedLoadedView();
    // "Preprocessing (done by nodes)": the nodes after this input that do
    // its preprocessing (text: tokenizer / vectorizers / Word Embeddings;
    // images: Resize, Normalize; audio: Spectrogram / Mel / MFCC), with Open
    // and Show on canvas, or Add the missing one (TOFIX129 B-8, B-9).
    void RenderPreprocessingNodes();

    // KNIME-style tabs
    void RenderTransformationTab();
    void RenderLimitRowsTab();
    void RenderMemoryTab();
    void RenderAuditTab();

    // Preview renderers
    void RenderTabularPreview();
    void RenderImagePreview();
    void RenderAudioPreview();
    void RenderTextPreview();

    // Core functionality
    void DetectFileType();
    void DetectFileCategory();
    void LoadPreview();
    void LoadColumnList();
    void RefreshColumnList();
    bool CanPageRegisteredPreview() const;
    void ResetPreviewPaging();
    void RequestPreviewPage(int64_t row_index);
    void PollPreviewPageResult();
    void UpdateRAMEstimate();
    void BrowseFile();
    void BrowseFolder();
    bool IsPreviewSupported() const;
    const char* PreviewUnavailableMessage() const;
    std::string CurrentSourcePath() const;
    std::string CurrentSourceLabel() const;
    const char* BackendSummary() const;
    const char* GetFileTypeName() const;

    // STATE: Source selection
    FileCategory file_category_ = FileCategory::Tabular;

    // STATE: File source
    char archive_member_[65537] = {};
    char file_path_[512] = {};
    char folder_path_[512] = {};
    // 0=Auto, 1=CSV, 2=TSV, 3=JSON, 4=Parquet, 5=Excel, 6=HDF5, 7=Feather, 8=Arrow, 9=TXT, 10=ARFF
    int detected_type_ = 0;
    size_t file_size_ = 0;

    // STATE: Tabular format options
    int delimiter_idx_ = 0;
    char custom_delimiter_[8] = ",";
    char decimal_point_ = '.';
    bool has_header_ = true;
    char quote_char_[4] = "\"";
    char missing_value_tokens_[128] = "na";
    int sheet_idx_ = 0;
    char sheet_range_[64] = {};
    bool json_lines_ = false;
    char json_path_[128] = {};

    // STATE: Image options
    ImageLayout image_layout_ = ImageLayout::ClassSubdirs;
    char labels_csv_[512] = {};
    // An image folder's class names by class index ("" keeps the label), saved
    // as the node's class_names; renaming does not reload the images.
    std::vector<std::string> class_names_edit_;
    std::vector<std::string> class_name_suggestions_;
    const void* class_suggestions_from_ = nullptr;  // the index table they were read from
    bool class_names_changed_ = false;

    // STATE: Audio options
    int sample_rate_ = 16000;
    float duration_sec_ = 5.0f;     // the length cap of Head, Centre and Random
    cyxwiz::AudioClipMode clip_mode_ = cyxwiz::AudioClipMode::Head;
    // The loaded set as the audio options show it (audio_input_presentation.h),
    // for the dataset named audio_facts_for_ (empty: not loaded). A load that
    // succeeds forgets them (ForgetLoadedSetFacts): an Apply under the same
    // name may have loaded another folder, CSV or rate.
    static constexpr const char* kFactsNotWorkedOut = "\x01";  // never a dataset name
    std::string audio_facts_for_ = kFactsNotWorkedOut;  // worked out on the first frame
    void ForgetLoadedSetFacts() {
        audio_facts_for_ = kFactsNotWorkedOut;
        audio_clip_view_for_ = kFactsNotWorkedOut;
    }
    std::optional<cyxwiz::audio_input_view::SetFacts> audio_facts_;
    std::vector<cyxwiz::audio_input_view::FormatChip> audio_format_chips_;
    // The clip card for the loaded clips' lengths, worked out again only when
    // the set, the mode, the length, the rate or the feature node change (it
    // counts every clip: not at the screen's rate).
    std::string audio_clip_view_for_ = kFactsNotWorkedOut;
    cyxwiz::audio_input_view::ClipView audio_clip_view_;

    // STATE: Text options (Phase 3). Populated by RenderTextColumns
    // and consumed by the text branch of Apply(). The dialog's text
    // category targets CSV / JSON / TXT files with an explicit text
    // column and optional label column — the tokenizer then builds
    // its vocabulary from the text corpus.
    char text_column_[128] = "text";
    char text_label_column_[128] = "label";
    char time_column_[128] = {};  // time series: rows sorted by it on load ("" = file order)
    // Time to event (TOFIX269 269.1): the event column beside the label (the
    // time); "" = none, the label is a plain regression label. The summary
    // of the loaded table's two columns is worked out once per choice.
    char event_column_[256] = {};
    struct EventColumnSummary {
        std::string key;      // dataset, time column, event column
        std::string summary;  // "n events · m censored (p%) · time a to b"
        std::string problem;  // what is wrong with the values, when anything is
        bool checked = false;  // false: the table is not in memory (checked when training starts)
        bool missing = false;  // rows with no time or no event
    };
    EventColumnSummary event_summary_;

    AudioLayout audio_layout_ = AudioLayout::ClassSubdirs;

    // Text layout — analogous to ImageLayout/AudioLayout, but with
    // "SingleFile" meaning CSV/JSON/TXT picked via the shared file
    // picker (the default — this is how most Kaggle text datasets
    // ship) and "CorpusSubdirs" meaning folder/<class>/*.txt with a
    // folder chosen in Source. The underlying
    // TextDataset class auto-detects file vs directory at construction
    // time, so the dispatch is purely a dialog-level choice about
    // which picker to show.
    TextLayout text_layout_ = TextLayout::SingleFile;
    char audio_labels_csv_[512] = {};
    char audio_filename_col_[64] = {};   // empty = auto-detect
    char audio_label_col_[64] = {};      // empty = auto-detect
    char audio_group_col_[64] = {};      // empty = none (never guessed)

    // STATE: Column selection
    bool select_all_columns_ = true;
    std::vector<std::string> available_columns_;
    std::vector<bool> selected_columns_;
    int label_column_idx_ = -1;  // Index of label/target column (-1 = none selected)
    bool sequence_tagging_ = false;  // "Sequence (token tagging)" category chosen
    // Paired speech chosen (file_category_ is then Audio: the audio loader
    // reads it), its settings, the file's start and the loaded set's rows.
    bool paired_speech_ = false;
    cyxwiz::audio_input_view::PairedSpeechSettings paired_;
    cyxwiz::PairedSpeechHead paired_head_;
    std::string paired_head_for_ = kFactsNotWorkedOut;
    std::shared_ptr<const cyxwiz::AudioManifest> paired_manifest_;
    std::optional<cyxwiz::audio_input_view::PairedLoadedSet> paired_loaded_;
    std::string paired_manifest_for_ = kFactsNotWorkedOut;
    // The loaded set's words, worked out again only when the set (held, so
    // never mistaken for another at the same address), the split or the
    // feature node changes (a set can hold hundreds of thousands of rows).
    std::shared_ptr<PairedViewCache> paired_view_;
    bool sequence_loaded_ = false;   // the node carried the sequence contract
    std::string sequence_token_column_;
    std::string sequence_pos_column_;
    std::string sequence_tag_column_;
    std::string sequence_sentence_column_;
    int sequence_max_length_ = 0;

    // STATE: Row filter
    int skip_rows_ = 0;
    int max_rows_ = 0;

    // (Removed: memory_policy_, auto_chunk_size_, chunk_size_kb_, lru_chunks_,
    //  prefetch_enabled_. These were remnants of the pre-Arrow streaming/LRU
    //  path that never shipped. v0.2.0 uses Arrow as the sole tabular data
    //  path with automatic block_size detection in LoadCSVToArrow.)

    // STATE: Advanced-tab escape hatch for the Parquet disk-backed path.
    // Default off — LoadTabularCSV picks in-memory vs disk-backed automatically
    // based on file size. Setting this to true forces the Parquet cache path
    // even for small datasets, so power users can test/verify that path on
    // their own machine. Tracked separately from the auto-detect so the
    // default UX stays fully automatic.
    bool force_disk_backed_ = false;

    // STATE: Which backing store the most recent Apply() actually used.
    // 0 = not loaded, 1 = in-memory Arrow, 2 = disk-backed Parquet.
    // Used by the Memory tab's Current Status section to tell the user
    // which path the engine picked for their data.
    int loaded_backend_ = 0;

    // STATE: Async load state for every category path. The CSV /
    // Parquet-convert / image-scan / text-tokenize / audio-scan steps
    // can each take multiple seconds on real datasets, so they run on
    // AsyncTaskManager workers. The worker writes into AsyncLoadState
    // and sets done.store(true) LAST; PollAsyncLoadResult drains it on
    // the UI thread on the next frame.
    //
    // The struct lives in cyxwiz::loaders so the loader module and the
    // dialog share one definition. Aliased locally to keep existing
    // unqualified `AsyncLoadState` usages in the dialog .cpp working.
    //
    // shared_ptr ownership means the worker can outlive the dialog —
    // its capture keeps the memory alive until the task finishes.
    using AsyncLoadState = cyxwiz::loaders::AsyncLoadState;
    std::shared_ptr<AsyncLoadState> async_load_state_;
    bool is_loading_async_ = false;
    uint64_t loading_task_id_ = 0;
    // Animated dot count for the "Loading..." UI placeholder.

    // Drains the async load result if the worker has finished. Called from
    // RenderContent() every frame; cheap when no load is in flight. Writes
    // back to loaded_*, node_->parameters, and apply_status_message_.
    void PollAsyncLoadResult();

    // STATE: Preview
    std::vector<std::string> preview_columns_;
    std::vector<std::vector<std::string>> preview_data_;
    std::unique_ptr<cyxwiz::ImageGalleryView> image_preview_;  // an image folder's first images
    int64_t preview_total_rows_ = 0;
    int64_t preview_next_offset_ = 0;
    bool preview_has_next_ = false;
    std::string preview_backend_;
    std::vector<std::pair<std::string, size_t>> label_distribution_;
    std::string label_distribution_column_;
    std::string label_distribution_error_;
    size_t label_distribution_total_ = 0;
    DataPreviewViewState preview_view_;
    int preview_sample_rows_ = 100;
    bool preview_loaded_ = false;
    std::string preview_error_;
    float estimated_ram_mb_ = 0.0f;

    struct PreviewPageLoadState {
        std::atomic<bool> done{false};
        uint64_t generation = 0;
        int64_t offset = 0;
        cyxwiz::DataPreviewPage page;
    };
    data_input::PreviewPageCache preview_page_cache_{100, 5};
    std::shared_ptr<PreviewPageLoadState> preview_page_state_;
    uint64_t preview_page_task_id_ = 0;
    uint64_t preview_generation_ = 0;
    int64_t preview_loading_offset_ = -1;
    int64_t preview_failed_offset_ = -1;
    bool preview_is_paged_ = false;
    bool preview_page_loading_ = false;
    std::string preview_page_error_;

    // STATE: Apply feedback
    bool apply_in_progress_ = false;
    bool apply_success_ = false;
    std::string apply_status_message_;
    // The links the last Apply removed with the node's paired speech pins,
    // one line each, shown under the strip.
    std::vector<std::string> removed_links_;
    // Apply's work on the node and its load; Apply wraps it with the pins.
    void ApplyToNode();
    std::chrono::steady_clock::time_point apply_started_at_{};
    float last_load_elapsed_ms_ = -1.0f;
    int64_t loaded_rows_ = 0;
    int64_t loaded_cols_ = 0;
    int64_t loaded_classes_ = -1;   // -1 = not known (tables)
    size_t loaded_memory_bytes_ = 0;
    // True for image/audio datasets where loaded_memory_bytes_ is the
    // *if-fully-cached* size estimate, not actual RAM use. The Memory tab
    // displays "(estimated, lazy)" so users don't think the dataset is
    // sitting in RAM when it isn't.
    bool loaded_memory_is_estimate_ = false;
    std::string loaded_dataset_name_;
    std::vector<cyxwiz::DatasetAuditIssue> audit_issues_;

    // STATE: Data profiling: Data Studio's profile view of the loaded dataset
    // (TOFIX148 D2), roles read-only here.
    std::unique_ptr<cyxwiz::ProfileView> profile_view_;
    std::string profile_dataset_;  // the dataset profile_view_ shows

    // STATE: Memory management
    enum class DataLoadState { NotLoaded, OnDisk, InMemory };
    DataLoadState data_load_state_ = DataLoadState::NotLoaded;

    // Helper methods
    void UpdateTextLabelDistribution();
    void RenderTextLabelDistribution();
    void RenderDataProfilingTab();
    void UnloadDataset();
    std::string GenerateDatasetName() const;
    static std::string FormatBytes(size_t bytes);
};

/**
 * DataOutputDialog - Universal smart data output configuration (KNIME-style)
 */
class DataOutputDialog : public NodeConfigDialog {
public:
    DataOutputDialog(MLNode* node);
    void Apply() override;
    void Reset() override;
    ImVec2 GetDefaultSize() const override { return ImVec2(720, 340); }
    bool TracksChanges() const override { return true; }

protected:
    void RenderContent() override;

private:
    void LoadFromNode();

    char file_path_[512] = {};
    int output_type_ = 0;  // 0 CSV, 1 Parquet
    int path_base_ = 0;    // a relative path against: 0 the project folder, 1 the exports folder
};

/**
 * DataConvertDialog - Data utility dialog for one-time dataset format conversion.
 */
class DataConvertDialog : public NodeConfigDialog {
public:
    DataConvertDialog(MLNode* node);
    ~DataConvertDialog() override;
    void Apply() override;
    void Reset() override;
    bool IsBusy() const override { return preview_loading_ || conversion_state_ != nullptr; }
    ImVec2 GetDefaultSize() const override { return ImVec2(820, 620); }

protected:
    void RenderContent() override;

private:
    void LoadFromNode();
    void RenderSourceTab();
    void RenderOutputTab();
    void RenderOptionsTab();
    void RenderPreviewTab();
    void RenderRunTab();
    void RenderLogsTab();
    cyxwiz::DataConvertOptions BuildOptions() const;
    void PreviewInput();
    void PollPreviewResult();
    void CancelPreview();
    void RunConversion();
    void PollConversionResult();
    void SetStatus(std::string message, bool is_error);
    void AddLogLine(const std::string& message);

    using PreviewLoadState = cyxwiz::DataConvertPreviewTaskResult;
    std::shared_ptr<cyxwiz::DataConvertTaskResult> conversion_state_;
    uint64_t conversion_task_id_ = 0;

    char input_path_[512] = {};
    char output_path_[512] = {};
    std::string input_format_ = "auto";
    std::string output_format_ = "auto";
    char excel_sheet_[256] = {};
    char excel_start_column_[32] = "A";
    char delimiter_[8] = ",";
    char decimal_point_ = '.';
    bool auto_detect_delimiter_ = true;
    bool has_header_ = true;
    bool allow_newlines_in_values_ = true;
    int skip_rows_ = 0;
    int compression_ = 1;
    int row_group_size_ = 1048576;
    bool overwrite_ = false;
    bool create_parent_dirs_ = true;
    bool write_manifest_ = true;
    cyxwiz::DataConvertPreview preview_;
    cyxwiz::DataConvertResult last_result_;
    std::shared_ptr<PreviewLoadState> preview_load_state_;
    uint64_t preview_task_id_ = 0;
    bool preview_loading_ = false;
    std::string status_message_ = "Not run";
    bool status_is_error_ = false;
    std::vector<std::string> log_lines_;
};

/**
 * DataLoaderDialog - Configures batch iteration: batch size, shuffle, drop_last, num_workers
 * Single source of truth for batching behavior. Optimizer nodes should NOT carry batch_size.
 */
class DataLoaderDialog : public NodeConfigDialog {
public:
    DataLoaderDialog(MLNode* node);
    void Apply() override;
    void Reset() override;
    ImVec2 GetDefaultSize() const override { return ImVec2(1080, 780); }

protected:
    void RenderContent() override;

private:
    int epochs_ = 10;
    int batch_size_ = 32;
    bool shuffle_ = true;
    bool drop_last_ = false;
    int num_workers_ = 0;
    int prefetch_factor_ = 2;
    int log_interval_ = 10;
    int validation_freq_ = 1;
    int seed_ = 42;
    int model_seed_ = -1;
    int grad_accum_steps_ =
        cyxwiz::training_contract::kGradientAccumulationStepsDefault;
    bool balance_classes_ = false;
    int balance_mode_index_ = 0;
    char balance_target_[32] = "max";
    int balance_seed_ = 42;
    bool pin_memory_requested_ = false;  // Read-only legacy compatibility state.
    bool save_best_checkpoint_ = true;
    int keep_resume_checkpoints_ = 1;
    int resume_checkpoint_every_minutes_ = 15;
    int early_stopping_patience_ = 5;
    char checkpoint_dir_[512] = "";
    char initialize_from_checkpoint_[512] = "";
    // Start from: 0 random weights, 1 a checkpoint of an earlier run, 2 a weights file.
    int start_from_ = 0;
    char initialize_from_weights_file_[512] = "";
    // The weights file read and matched to the compiled graph off the UI
    // thread; the state is shared with the worker, so closing the dialog
    // mid-read is safe.
    struct WeightsProbe;
    std::shared_ptr<WeightsProbe> weights_probe_;
    std::string weights_probe_key_;      // the file and compile the shown result is of
    bool weights_view_ready_ = false;
    cyxwiz::WeightReportView weights_view_;
    std::string weights_error_;
    bool weights_report_open_ = false;
    int weights_report_filter_ = 0;
    void LoadStartFrom(const std::map<std::string, std::string>& parameters);
    void RenderStartFrom();
    void RenderWeightsCard(bool path_committed);
    void RenderWeightsReport();
    DataLoaderGenerationTab generation_tab_;
    GenerationTabDataset generation_dataset_;
    bool generation_dataset_resolved_ = false;
};

/**
 * DataSplitDialog - Configures train/val/test ratios and split seed
 * Single source of truth for dataset partitioning.
 */
class DataSplitDialog : public NodeConfigDialog {
public:
    DataSplitDialog(MLNode* node);
    void Apply() override;
    void Reset() override;
    ImVec2 GetDefaultSize() const override { return ImVec2(620, 620); }

protected:
    void RenderContent() override;

private:
    void RefreshResolvedManifest();

    float train_ratio_ = 0.8f;
    float val_ratio_ = 0.1f;
    float test_ratio_ = 0.1f;
    int seed_ = 42;
    bool stratified_ = true;
    bool shuffle_ = true;  // the split's own Shuffle (not the Data Loader's batch shuffle)
    bool resolution_attempted_ = false;
    cyxwiz::ResolvedDatasetPartitions resolved_partitions_;
    std::string resolution_status_;
    std::string migration_status_;
};

/**
 * NodeConfigDialogFactory - Creates appropriate dialog for a node type
 */
class NodeConfigDialogFactory {
public:
    static NodeConfigDialogFactory& Instance();
    using DialogCreator = std::function<std::unique_ptr<NodeConfigDialog>(MLNode*)>;
    void RegisterDialog(NodeType type, DialogCreator creator);
    bool HasDialog(NodeType type) const;
    std::unique_ptr<NodeConfigDialog> CreateDialog(MLNode* node);

private:
    NodeConfigDialogFactory();
    std::map<NodeType, DialogCreator> creators_;
};

bool ShouldShowOpenDialogButton(NodeType type);

} // namespace gui
