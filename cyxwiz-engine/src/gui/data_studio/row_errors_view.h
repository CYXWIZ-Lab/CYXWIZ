#pragma once

// Data Studio > Results > Test > Errors, for a model whose answer is a row of
// numbers or a picture (TOFIX222): how the rows' errors are spread and the ones
// above a typed error, the rows by their error in pages, and the chosen row
// beside what the model gave back. The figures, orders and words are
// core/row_errors_presentation's; what a test does not keep is read again a page
// at a time by core/tested_rows, in a background job.

#include "explore_tab.h"
#include "../../core/row_errors_presentation.h"
#include "../../core/test_executor.h"
#include "../../core/tested_rows.h"

#include <array>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <string>
#include <vector>

namespace cyxwiz {

class RowErrorsView {
public:
    ~RowErrorsView() { ReleaseTextures(); }

    // The test on screen.
    struct Shown {
        const TestingMetrics& metrics;          // has row_errors
        const std::vector<int>& largest_first;  // test_report::View::largest_errors
        uint64_t version;                       // changes whenever the shown test does
        std::shared_ptr<TestedRows> rows;       // reads its rows again; null: they cannot be
        const char* not_kept = "";              // why, for a null `rows`
    };
    void Render(const Shown& shown);
    // The Test view left the screen: lets go of the textures, the data held open
    // and a page on its way.
    void Leave();

    std::function<void(int row)> show_in_table;  // the Predictions tab at a row of the test

private:
    // What the cards and the lists show.
    enum class Kind {
        Pictures,
        Numbers,  // each column of a row
        Errors,   // the errors alone
    };
    // The rows of a page. Of numbers the test kept they are made at once.
    struct Page {
        std::string key;
        RowsReadAgain read;
        std::vector<std::string> words;                     // where each row is furthest off
        std::vector<row_errors::RowPictures> on_cards, in_large;  // as the cards and the chosen row draw them
        std::string error;
        bool ok() const { return error.empty(); }
        size_t Bytes() const;
    };
    using Textures = std::array<unsigned int, 3>;  // the row, the model's, where they differ

    void StartTest(const Shown& shown, const row_errors::Ranking& ranking);
    const Page* FindPage(const Shown& shown, const row_errors::Ranking& ranking);
    Page KeptPage(const TestingMetrics& m, const std::vector<int>& rows) const;
    const Page* Keep(Page page);
    void RenderSpread(const Shown& shown, const row_errors::Ranking& ranking);
    void RenderBars(float width);
    void RenderOrder(const row_errors::Ranking& ranking);
    void RenderCards(const Shown& shown, const row_errors::Ranking& ranking, const Page* page);
    void RenderLines(const Shown& shown, const row_errors::Ranking& ranking, const Page* page);
    void RenderRow(const Shown& shown, const row_errors::Ranking& ranking, const Page* page);
    void RenderRowPictures(const Page& page, size_t at);
    void RenderRowColumns(const Page& page, size_t at, double error);
    void SavePictures(const Shown& shown, int row, const row_errors::RowPictures& pictures);
    void HandleKeys(size_t rows);
    void Choose(size_t place, bool scroll = true);
    size_t OnAPage() const { return kind_ == Kind::Pictures ? row_errors::kPicturesAPage : row_errors::kRowsAPage; }
    void ReleaseTextures();

    // Of the shown test.
    uint64_t version_ = UINT64_MAX;
    Kind kind_ = Kind::Errors;
    bool values_kept_ = false;  // by the test itself: no row is read again
    row_errors::RowForm form_;
    row_errors::Spread spread_;
    std::shared_ptr<TestedRows> rows_;
    double limit_ = 0.0;
    size_t place_ = 0;  // the chosen row's, in the order shown
    std::string message_;      // what became of the rows saved
    std::string row_message_;  // and of the chosen row's pictures

    int order_ = 0;  // row_errors::Order
    int columns_ = 1;  // of cards
    bool scroll_to_row_ = false;

    std::list<Page> pages_;  // the latest first
    ExploreJob<Page> job_;
    std::string asked_;    // the page the job reads
    std::string problem_;  // why the page shown has no rows

    std::string textures_of_;  // the page and the colours they were made from
    std::vector<Textures> small_;
    std::string large_of_;
    Textures large_{};
};

}  // namespace cyxwiz
