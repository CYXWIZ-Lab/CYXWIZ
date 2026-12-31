#pragma once

// What the Data Loader's dialog asks the side that trains for. The window that
// owns both gives them to Properties; the dialog says what is missing without.

#include <functional>
#include <string>

namespace cyxwiz {
class AudioPlayer;
}

namespace gui {

struct DataLoaderRunHooks {
    // The largest batch that fits on the training device, tried with real
    // steps of this graph.
    struct BatchSizeSearch {
        std::string unavailable;  // why it cannot be tried now, and what to do; empty: `run` is set
        struct Found {
            int batch_size = 0;  // 0: none was found, `words` say why
            std::string words;   // "256 fits, 512 does not"
        };
        // Blocks, on a worker. `stopped` is asked between tries, `trying` told
        // each size before it is tried.
        std::function<Found(const std::function<bool()>& stopped, const std::function<void(int)>& trying)> run;
    };
    // Called on the UI thread when the button is pressed: takes what the search
    // needs from the graph. `first`: the size to start from.
    std::function<BatchSizeSearch(int loader_id, int first)> find_largest_batch;
    // "3.1 % of the time" the last run's model waited for data; empty: it has not run.
    std::function<std::string(int loader_id)> waited_for_data;
    cyxwiz::AudioPlayer* player = nullptr;  // plays a batch's sounds; null: they are drawn only
};

}  // namespace gui
