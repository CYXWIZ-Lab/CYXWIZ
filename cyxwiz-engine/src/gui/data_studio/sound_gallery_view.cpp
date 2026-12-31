#include "sound_gallery_view.h"

#include "../icons.h"
#include "../ui_buttons.h"
#include "../ui_tokens.h"
#include "../ui_widgets.h"
#include "../../core/async_task_manager.h"
#include "../../core/audio_manifest.h"
#include "../../core/data_registry.h"
#include "../../core/live_graph_compile.h"
#include "../../core/media_row_filter.h"
#include "../../core/sample_parts.h"
#include "../../core/sound_index_service.h"

#include <cyxwiz/device.h>

#include <algorithm>
#include <cmath>
#include <utility>

namespace cyxwiz {

namespace {

namespace sg = sound_gallery;

constexpr float kSideWidth = 280.0f;  // the viewer's facts

// `text` in one line of at most `width` px, over a tile.
void TileLabel(ImDrawList* draw, const ImVec2& at, const std::string& text, const ImVec4& colour, float width) {
    if (width < 12.0f) return;
    draw->AddText(at, ui::ToU32(colour), ui::FitInMiddle(text, width).c_str());
}

}  // namespace

void SoundGalleryView::Voice::Forget() {
    if (mel_task) AsyncTaskManager::Instance().Cancel(std::exchange(mel_task, 0));
    mel_wanted.reset();
    mel.reset();
    mel_key.clear();
    sound.reset();
    what.clear();
    peaks = {};
    peaks_of = {};
}

SoundGalleryView::~SoundGalleryView() {
    if (heard_task_) AsyncTaskManager::Instance().Cancel(heard_task_);
}

bool SoundGalleryView::Shows(const std::string& dataset) const { return DataRegistry::Instance().IsAudioDataset(dataset); }

void SoundGalleryView::SetDataset(const std::string& dataset) {
    if (dataset == dataset_) return;
    Leave();
    dataset_ = dataset;
    index_.reset();
    recordings_.reset();
    parts_key_.clear();
    ++generation_;
}

uint64_t SoundGalleryView::Refresh() {
    auto index = GetSoundIndex(dataset_);
    // While the graph compiles, the parts stay as they were.
    const TrainingConfiguration* config = live_compile_ ? live_compile_->Config() : nullptr;
    std::string key = config ? PartsKey(*config, dataset_) : parts_key_;
    // Which recordings are left out is a compile's: no key of its own.
    if (config && !key.empty() && !config->excluded_files.empty())
        key += "|left out in " + std::to_string(live_compile_->ResultSerial());
    if (index == index_ && key == parts_key_) return generation_;
    if (index != index_) {
        row_ = -1;  // other files, or read again
        reader_.Forget();
        file_.Forget();
        heard_.Forget();
        heard_key_.clear();
    }
    index_ = std::move(index);
    parts_key_ = std::move(key);
    ++generation_;
    recordings_.reset();
    if (!index_) return generation_;
    std::optional<samples::Category> parts;
    left_out_.clear();
    if (config && GraphReads()) {
        const AudioManifest& manifest = *index_->manifest;
        std::vector<size_t> usable = manifest.UsableRows();
        if (dataset_ == config->dataset_name && !config->excluded_files.empty()) {
            const std::unordered_set<std::string> files(config->excluded_files.begin(), config->excluded_files.end());
            std::erase_if(usable, [&](size_t row) {
                const bool out = files.contains(manifest.rows[row].path);
                if (out) left_out_.insert(row);
                return out;
            });
        }
        parts = PartsOfSamples(*config, dataset_, usable, manifest.Labels(), manifest.Groups());
    }
    recordings_ = std::make_unique<sg::Recordings>(index_, std::move(parts));
    return generation_;
}

void SoundGalleryView::RenderWaiting() {
    RenderIndexWaiting("recordings", GetSoundIndexStatus(dataset_), [this] {
        if (const auto entry = DataRegistry::Instance().CopyAudioDatasetEntry(dataset_)) BuildSoundIndexInBackground(dataset_, *entry);
    }, [this] { StopSoundIndex(dataset_); });
}

void SoundGalleryView::Leave() {
    play_when_read_ = false;
    if (playing_.empty()) return;
    if (player_ && player_->Playing(playing_)) player_->Stop();
    playing_.clear();
}

std::string SoundGalleryView::Id(size_t row) const { return "samples\n" + recordings_->Path(row); }

void SoundGalleryView::Play(const Voice& voice, double from) {
    if (!player_ || !voice.sound || !voice.sound->error.empty()) return;
    player_->Play(voice.sound->samples, voice.sound->sample_rate, voice.id, from);
    playing_ = voice.id;
}

void SoundGalleryView::PlayOrStop(size_t row) {
    if (!player_) return;
    Show(row);
    if (player_->Playing(file_.id) || player_->Playing(heard_.id)) {
        player_->Stop();
        return;
    }
    // What is shown is what is heard.
    const Voice& voice = HeardIsShown() ? heard_ : file_;
    if (voice.sound) Play(voice);
    else play_when_read_ = true;
}

void SoundGalleryView::Show(size_t row) {
    if (row_ != static_cast<long long>(row)) {
        Leave();  // the one shown before
        row_ = static_cast<long long>(row);
        window_ = {};
        file_.Forget();
        heard_.Forget();
        heard_key_.clear();
        file_.id = Id(row);
        heard_.id = file_.id + "\nheard";
        reader_.Read(index_->Path(row), [this] {
            file_.sound = reader_.Sound();
            const AudioFileHeader& header = file_.sound->header;
            if (file_.sound->error.empty())
                file_.what = sg::FormatText(header.sample_rate, header.channels, header.sample_format);
            if (play_when_read_ && !HeardIsShown()) {
                play_when_read_ = false;
                Play(file_);
            }
        });
    }
    if (compare_ != 0) ReadHeard(row);
}

void SoundGalleryView::ReadHeard(size_t row) {
    if (!GraphReads()) return;
    const TrainingConfiguration* config = live_compile_ ? live_compile_->Config() : nullptr;
    if (!config) return;
    const bool left_out = left_out_.contains(row);
    const std::string key = std::to_string(row) + (left_out ? "|left out|" : "|") + HeardClipKey(config->audio_preprocessing);
    if (key == heard_key_) return;
    auto entry = DataRegistry::Instance().CopyAudioDatasetEntry(dataset_);
    if (!entry || entry->manifest != index_->manifest) return;  // loaded again: the index follows
    if (left_out) *entry = WithoutExcludedFiles(std::move(*entry), dataset_, *config);  // and says so
    heard_key_ = key;
    heard_.Forget();
    if (heard_task_) AsyncTaskManager::Instance().Cancel(std::exchange(heard_task_, 0));
    heard_wanted_ = std::make_shared<int>();
    auto made = std::make_shared<HeardClip>();
    made->sound.error = "What the model hears was not computed.";
    heard_task_ = AsyncTaskManager::Instance().RunAsync(
        "What the model hears",
        [entry = *entry, features = config->audio_preprocessing, row, made](LambdaTask&) {
            Device::ActivateProcessDeviceOnThisThread();
            *made = HearClip(entry, features, row);
        },
        nullptr,
        [this, made](bool, const std::string&) {
            heard_task_ = 0;
            heard_.sound = std::make_shared<const clip::Sound>(std::move(made->sound));
            heard_.what = std::move(made->what);
            heard_.view.SoundChanged();
            if (HeardIsShown() && std::exchange(play_when_read_, false)) Play(heard_);
        },
        heard_wanted_);
}

void SoundGalleryView::ReadMel(Voice& voice) {
    const clip::GraphMel* graph = graph_mel_ ? graph_mel_() : nullptr;
    const std::string key = graph ? "graph\n" + graph->key : std::string("plain");
    if (key == voice.mel_key) return;
    voice.mel_key = key;
    voice.mel.reset();
    if (voice.mel_task) AsyncTaskManager::Instance().Cancel(std::exchange(voice.mel_task, 0));
    voice.mel_wanted = std::make_shared<int>();
    auto made = std::make_shared<clip::Mel>();
    made->error = "The Mel was not computed.";
    voice.mel_task = AsyncTaskManager::Instance().RunAsync(
        "Computing a Mel preview",
        [sound = voice.sound, made, wanted = graph ? std::optional(*graph) : std::nullopt](LambdaTask&) {
            Device::ActivateProcessDeviceOnThisThread();
            *made = wanted ? clip::MelOfGraph(*sound, *wanted) : clip::FinerMel(*sound);
        },
        nullptr,
        [&voice, made](bool, const std::string&) {
            voice.mel_task = 0;
            voice.mel = std::move(*made);
            voice.view.MelChanged();
        },
        voice.mel_wanted);
}

// The recording's small wave at its true level, and where it plays.
void SoundGalleryView::Wave(size_t row, const ImVec2& at, const ImVec2& size) const {
    const SoundFacts& facts = index_->facts[row];
    const ui::Tokens& t = ui::CurrentTokens();
    ImDrawList* draw = ImGui::GetWindowDrawList();
    const float middle = at.y + size.y * 0.5f;
    if (!facts.error.empty()) {
        const ImVec2 icon = ImGui::CalcTextSize(ICON_FA_TRIANGLE_EXCLAMATION);
        draw->AddText(ImVec2(at.x + (size.x - icon.x) * 0.5f, middle - icon.y * 0.5f), ui::ToU32(t.caution), ICON_FA_TRIANGLE_EXCLAMATION);
        return;
    }
    const auto columns = static_cast<size_t>(std::clamp<int64_t>(facts.frames, 1, kSoundWaveColumns));
    const float step = size.x / static_cast<float>(columns);
    const float scale = facts.peak * size.y * 0.5f / 127.0f;
    const ImU32 colour = ui::ToU32(t.series[1]);
    for (size_t c = 0; c < columns; ++c) {
        const float top = middle - static_cast<float>(facts.wave[2 * c + 1]) * scale;
        const float bottom = middle - static_cast<float>(facts.wave[2 * c]) * scale;
        const float x = at.x + step * static_cast<float>(c);
        draw->AddRectFilled(ImVec2(x, top), ImVec2(x + std::max(1.0f, step - (step > 3.0f ? 1.0f : 0.0f)), std::max(bottom, top + 1.0f)), colour);
    }
    if (player_ && player_->Playing(Id(row)) && facts.Seconds() > 0.0) {
        const float x = at.x + size.x * static_cast<float>(std::min(1.0, player_->Position() / facts.Seconds()));
        draw->AddRectFilled(ImVec2(x - 1.0f, at.y), ImVec2(x + 1.0f, at.y + size.y), ui::ToU32(t.accent));
    }
}

// Play, or Stop while it plays; true when pressed.
bool SoundGalleryView::PlayIcon(size_t row) {
    const bool playing = player_ && player_->Playing(Id(row));
    const SoundFacts& facts = index_->facts[row];
    if (!ui::GhostButton(playing ? ICON_FA_STOP "##play" : ICON_FA_PLAY "##play", player_ && facts.error.empty(),
                         "There is no sound to play"))
        return false;
    if (playing) {
        player_->Stop();
    } else {
        Leave();  // what the model hears of it may play
        compare_ = 0;  // a tile shows the file's sound
        PlayOrStop(row);
    }
    return true;
}

float SoundGalleryView::TileHeight(float width) const {
    return std::max(width * 0.62f, 2.0f * ImGui::GetTextLineHeight() + ui::ButtonHeight(ui::ButtonSize::Small) + 8.0f);
}

bool SoundGalleryView::Tile(size_t row, const ImVec2& size, const SampleTileText& text, bool selected, bool* opened) {
    const ui::Tokens& t = ui::CurrentTokens();
    const ImVec2 at = ImGui::GetCursorScreenPos(), end(at.x + size.x, at.y + size.y);
    ImGui::BeginGroup();
    ImGui::SetNextItemAllowOverlap();
    bool clicked = ImGui::InvisibleButton("##tile", size);
    const bool hovered = ImGui::IsItemHovered();
    if (opened && hovered && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) *opened = true;
    ImDrawList* draw = ImGui::GetWindowDrawList();
    draw->AddRectFilled(at, end, ui::ToU32(t.bg_input), 4.0f);
    if (selected) {
        draw->AddRectFilled(at, end, ui::ToU32(t.selection), 4.0f);
        draw->AddRect(ImVec2(at.x + 1.0f, at.y + 1.0f), ImVec2(end.x - 1.0f, end.y - 1.0f), ui::ToU32(t.accent), 4.0f, 0, 2.0f);
    } else if (hovered) {
        draw->AddRectFilled(at, end, ui::ToU32(t.hover), 4.0f);
    }
    const float line = ImGui::GetTextLineHeight(), inside = size.x - 12.0f;
    if (!opened) {  // a neighbour in the viewer's strip: its wave alone
        Wave(row, ImVec2(at.x + 6.0f, at.y + 6.0f), ImVec2(inside, size.y - 12.0f));
    } else {
        const float button = ui::ButtonHeight(ui::ButtonSize::Small);
        const float top = at.y + line + 6.0f, bottom = end.y - button - 4.0f;
        Wave(row, ImVec2(at.x + 6.0f, top), ImVec2(inside, std::max(4.0f, bottom - top)));
        float left = inside;
        if (text.flag && !text.flag->empty()) {
            const float w = std::min(ImGui::CalcTextSize(text.flag->c_str()).x, inside);
            TileLabel(draw, ImVec2(end.x - 6.0f - w, at.y + 3.0f), *text.flag, t.caution, w + 1.0f);
            left -= w + 6.0f;
        }
        if (text.size && !text.size->empty()) TileLabel(draw, ImVec2(at.x + 6.0f, at.y + 3.0f), *text.size, t.text_dim, left);
        // Under the wave: Play, then its category and its name.
        const float play_w = ui::ButtonWidth(ICON_FA_PLAY, ui::ButtonSize::Small);
        const float words_y = end.y - 2.0f - button + (button - line) * 0.5f;
        float x = at.x + play_w + 8.0f;
        for (const auto& [words, colour] : {std::pair(text.tag, t.text), std::pair(text.name, t.text_dim)}) {
            if (!words || words->empty()) continue;
            TileLabel(draw, ImVec2(x, words_y), *words, colour, end.x - 6.0f - x);
            x += ImGui::CalcTextSize(words->c_str()).x + 8.0f;
        }
        ImGui::SetCursorScreenPos(ImVec2(at.x + 2.0f, end.y - button - 2.0f));
        if (PlayIcon(row)) clicked = true;
    }
    ImGui::EndGroup();
    if (hovered) ImGui::SetTooltip("%.*s", static_cast<int>(index_->File(row).size()), index_->File(row).data());
    return clicked;
}

ImVec2 SoundGalleryView::ListPictureSize() const {
    return ImVec2(ui::ButtonWidth(ICON_FA_PLAY, ui::ButtonSize::Small) + 78.0f, ui::ButtonHeight(ui::ButtonSize::Small));
}

bool SoundGalleryView::ListPicture(size_t row, const ImVec2& size) {
    const bool pressed = PlayIcon(row);
    ImGui::SameLine(0.0f, 6.0f);
    const ImVec2 at = ImGui::GetCursorScreenPos();
    const ImVec2 wave(68.0f, size.y);
    ImGui::Dummy(wave);
    Wave(row, at, wave);
    return pressed;
}

void SoundGalleryView::RenderCompare() {
    static const char* kCompare[] = {"Original", "Model hears", "Side by side"};
    if (ui::SegmentedControl("##compare", kCompare, 3, &compare_) && row_ >= 0) ReadHeard(static_cast<size_t>(row_));
    ui::Tooltip("Model hears: at the Data Input's sample rate, after the graph's Voice Activity and Even Out the Level when "
                "it has them, and cut by the Clips setting. The Audio Augmentation's random steps and Normalize are left out.");
}

void SoundGalleryView::RenderVoice(Voice& voice, const char* title, float wave_height, float mel_height, bool zoom) {
    const ui::Tokens& t = ui::CurrentTokens();
    const float width = std::max(1.0f, ImGui::GetContentRegionAvail().x);
    ImGui::PushID(title);
    const std::shared_ptr<const clip::Sound> sound = voice.sound;
    if (!sound || !sound->error.empty()) {
        if (sound) {
            ImGui::PushTextWrapPos(0.0f);
            ImGui::TextColored(t.warning, "%s", sound->error.c_str());
            ImGui::PopTextWrapPos();
        } else {
            // Its room, so nothing below moves when it comes.
            const ImVec2 p = ImGui::GetCursorScreenPos();
            const float rest = 2.0f * ImGui::GetTextLineHeightWithSpacing() + ImGui::GetFrameHeightWithSpacing();
            ImGui::Dummy(ImVec2(width, wave_height + mel_height + rest));
            ImGui::GetWindowDrawList()->AddText(p, ui::ToU32(t.text_dim), "Reading the recording...");
        }
        ImGui::PopID();
        return;
    }
    const double length = sound->Seconds();
    if (player_) {
        const bool playing = player_->Playing(voice.id);
        SoundView::PlayRow(*player_, voice.id, sound->samples, sound->sample_rate);
        if (!playing && player_->Playing(voice.id)) playing_ = voice.id;
    }
    ImGui::PushTextWrapPos(0.0f);
    if (sound->cut)
        ImGui::TextColored(t.text_dim, "The first %d seconds are shown and played; it goes on after them.", clip::kShownSeconds);
    ImGui::PopTextWrapPos();

    sg::Window shown = window_.Length() > 0.0 ? sg::Moved(window_, 0.0, length) : sg::Window{0.0, length};
    ui::CardTitle(title, "wave, at its true level");
    if (voice.peaks.low.empty() || voice.peaks_of.from != shown.from || voice.peaks_of.to != shown.to) {
        if (shown.Whole(length)) {
            voice.peaks = sound->peaks;
        } else {
            const auto at = [&](double seconds) {
                return std::min(sound->samples->size(), static_cast<size_t>(std::llround(std::max(0.0, seconds) * sound->sample_rate)));
            };
            const auto first = sound->samples->begin() + static_cast<std::ptrdiff_t>(at(shown.from));
            const auto last = sound->samples->begin() + static_cast<std::ptrdiff_t>(std::max(at(shown.from), at(shown.to)));
            voice.peaks = PeaksOf(std::vector<float>(first, last));
        }
        voice.peaks.peak = 1.0f;  // full scale, whatever its own peak is
        voice.peaks_of = shown;
        voice.view.SoundChanged();
    }
    const bool playing = player_ && player_->Playing(voice.id);
    const double position = playing ? player_->Position() : -1.0;
    const bool inside = playing && position >= shown.from && position <= shown.to;
    const ImVec2 at = ImGui::GetCursorScreenPos();
    voice.view.Waveform(voice.peaks, shown.Length(), inside ? position - shown.from : -1.0, wave_height, false);
    const ImVec2 under = ImGui::GetCursorScreenPos();
    // A click plays from there; in the viewer the wheel zooms around the
    // cursor and a drag moves the part shown.
    ImGui::SetCursorScreenPos(at);
    ImGui::InvisibleButton("##wave", ImVec2(width, wave_height));
    const double here = shown.from + shown.Length() * std::clamp((ImGui::GetIO().MousePos.x - at.x) / width, 0.0f, 1.0f);
    if (ImGui::IsItemActivated()) dragged_ = false;
    if (zoom && ImGui::IsItemActive() && ImGui::IsMouseDragging(ImGuiMouseButton_Left, 3.0f)) {
        dragged_ = true;
        if (!shown.Whole(length)) window_ = sg::Moved(shown, -ImGui::GetIO().MouseDelta.x * shown.Length() / width, length);
    }
    if (ImGui::IsItemDeactivated() && ImGui::IsItemHovered() && !dragged_) Play(voice, here);
    if (zoom) {
        ImGui::SetItemKeyOwner(ImGuiKey_MouseWheelY);
        if (ImGui::IsItemHovered() && ImGui::GetIO().MouseWheel != 0.0f) {
            window_ = sg::Zoomed(shown, ImGui::GetIO().MouseWheel > 0.0f ? 0.8 : 1.25, here, length);
            if (window_.Whole(length)) window_ = {};
        }
    }
    ui::Tooltip(zoom ? "Click to play from here. The wheel zooms, a drag moves the part shown." : "Click to play from here.");
    ImGui::SetCursorScreenPos(under);

    // The times, each under its place.
    ImDrawList* draw = ImGui::GetWindowDrawList();
    ImGui::Dummy(ImVec2(width, ImGui::GetTextLineHeight()));
    for (const TimeMark& mark : sg::MarksIn(shown, static_cast<size_t>(std::clamp(width / 70.0f, 2.0f, 9.0f)))) {
        const float text = ImGui::CalcTextSize(mark.label.c_str()).x;
        const float x = at.x + width * static_cast<float>((mark.seconds - shown.from) / std::max(1e-9, shown.Length())) - text * 0.5f;
        draw->AddText(ImVec2(std::clamp(x, at.x, std::max(at.x, at.x + width - text)), under.y), ui::ToU32(t.text_faint), mark.label.c_str());
    }

    ReadMel(voice);
    const clip::GraphMel* graph = graph_mel_ ? graph_mel_() : nullptr;
    ImGui::PushTextWrapPos(0.0f);
    if (graph) ImGui::TextColored(t.text_dim, "Mel, as the graph's %s makes it", graph->node.c_str());
    else ImGui::TextColored(t.text_dim, "Mel; the graph has no Mel Spectrogram of its own");
    const ImVec2 picture = ImGui::GetCursorScreenPos();
    if (!voice.mel) {
        ImGui::Dummy(ImVec2(width, mel_height));
        draw->AddRectFilled(picture, ImVec2(picture.x + width, picture.y + mel_height), ui::ToU32(t.plot_bg), 4.0f);
        draw->AddText(ImVec2(picture.x + 10.0f, picture.y + 8.0f), ui::ToU32(t.text_dim), "Computing the Mel...");
    } else if (!voice.mel->error.empty()) {
        ImGui::TextColored(t.warning, "%s", voice.mel->error.c_str());
    } else {
        voice.view.MelImage(voice.mel->picture, mel_height, static_cast<float>(shown.from / std::max(1e-9, length)),
                            static_cast<float>(shown.to / std::max(1e-9, length)));
        if (inside) {
            const float x = picture.x + width * static_cast<float>((position - shown.from) / std::max(1e-9, shown.Length()));
            draw->AddRectFilled(ImVec2(x - 1.0f, picture.y), ImVec2(x + 1.0f, picture.y + mel_height), ui::ToU32(t.accent));
        }
    }
    if (voice.mel && !voice.mel->caption.empty()) ImGui::TextColored(t.text_faint, "%s", voice.mel->caption.c_str());
    if (!voice.what.empty()) ImGui::TextColored(t.text_dim, "%s", voice.what.c_str());
    ImGui::PopTextWrapPos();
    ImGui::PopID();
}

void SoundGalleryView::RenderVoices(float wave_height, float mel_height, bool zoom) {
    if (compare_ != 1) RenderVoice(file_, "Original", wave_height, mel_height, zoom);
    if (compare_ == 0) return;
    if (compare_ == 2) ImGui::Spacing();
    if (GraphReads()) {
        RenderVoice(heard_, "Model hears", wave_height, mel_height, zoom);
        return;
    }
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextColored(ui::CurrentTokens().text_dim, "The open graph does not read this set, so no model hears it.");
    ImGui::PopTextWrapPos();
}

void SoundGalleryView::RenderPreview(size_t row, float width) {
    Show(row);
    ImGui::BeginChild("##sound_preview", ImVec2(width, 0.0f), ImGuiChildFlags_AutoResizeY);
    RenderCompare();
    RenderVoices(56.0f, 90.0f, false);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(sg::Sentence(*recordings_, row).c_str());
    ImGui::PopTextWrapPos();
    ImGui::EndChild();
}

void SoundGalleryView::RenderViewerControls() {
    const double length = file_.sound ? file_.sound->Seconds() : 0.0;
    const sg::Window shown = window_.Length() > 0.0 ? window_ : sg::Window{0.0, length};
    const bool any = length > 0.0;
    const auto step = [&](double factor) {
        window_ = sg::Zoomed(shown, factor, (shown.from + shown.to) * 0.5, length);
        if (window_.Whole(length)) window_ = {};
    };
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(ui::CurrentTokens().text_dim, "Zoom");
    ImGui::SameLine();
    if (ui::GhostButton("Whole##zoom_whole", any, "The recording is being read", window_.Length() <= 0.0)) window_ = {};
    ImGui::SameLine();
    if (ui::SecondaryButton("-##zoom_out", any && window_.Length() > 0.0, "All of it is shown")) step(2.0);
    ImGui::SameLine();
    if (ui::SecondaryButton("+##zoom_in", any, "The recording is being read")) step(0.5);
    ImGui::SameLine();
    ImGui::AlignTextToFramePadding();
    if (any) ImGui::TextColored(ui::CurrentTokens().text_dim, "%.2f to %.2f s", shown.from, shown.to);
}

ImVec2 SoundGalleryView::StripTileSize() const { return ImVec2(84.0f, 44.0f); }

void SoundGalleryView::RenderViewer(size_t row, const samples::Facts& detail, float strip_height,
                                    const std::function<void()>& strip) {
    const ui::Tokens& t = ui::CurrentTokens();
    const ImGuiStyle& style = ImGui::GetStyle();
    Show(row);
    const bool side = ImGui::GetContentRegionAvail().x >= 760.0f;
    const float left = std::max(1.0f, side ? ImGui::GetContentRegionAvail().x - kSideWidth - style.ItemSpacing.x * 2.0f
                                           : ImGui::GetContentRegionAvail().x);
    const float room = ImGui::GetContentRegionAvail().y - strip_height - style.ItemSpacing.y * 2.0f;
    const float height = std::max(240.0f, side ? room : room * 0.6f);

    ImGui::BeginGroup();
    ImGui::BeginChild("##sound_viewer", ImVec2(left, height), ImGuiChildFlags_None);
    RenderCompare();
    // The pictures share the height the words leave, within bounds; it scrolls.
    const float voices = compare_ == 2 && GraphReads() ? 2.0f : 1.0f;
    const float words = ImGui::GetFrameHeightWithSpacing() + 6.0f * ImGui::GetTextLineHeightWithSpacing();
    const float pictures = std::max(120.0f, (ImGui::GetContentRegionAvail().y - words * voices) / voices);
    RenderVoices(std::clamp(pictures * 0.45f, 56.0f, 260.0f), std::clamp(pictures * 0.55f, 64.0f, 320.0f), true);
    ImGui::EndChild();
    ImGui::BeginChild("##sound_strip", ImVec2(left, strip_height), ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
    strip();
    ImGui::EndChild();
    ImGui::EndGroup();

    if (side) ImGui::SameLine(0.0f, style.ItemSpacing.x * 2.0f);
    ImGui::BeginChild("##sound_facts", ImVec2(side ? kSideWidth : 0.0f, side ? height + strip_height + style.ItemSpacing.y : 0.0f),
                      side ? ImGuiChildFlags_None : ImGuiChildFlags_AutoResizeY);
    ImGui::PushTextWrapPos(0.0f);
    ImGui::TextUnformatted(sg::Sentence(*recordings_, row).c_str());
    ImGui::Spacing();
    for (const auto& [what, value] : detail) {
        ImGui::TextColored(t.text_dim, "%s", what.c_str());
        ImGui::TextUnformatted(value.c_str());
    }
    ImGui::PopTextWrapPos();
    ImGui::EndChild();
}

}  // namespace cyxwiz
