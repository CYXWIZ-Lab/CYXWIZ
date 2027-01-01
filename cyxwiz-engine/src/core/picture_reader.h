#pragma once

// The reader of a Picture pin (part_reader.h): a table's column whose cells name
// picture files. The different files are read once into a prepared set, by the
// steps and the cache of a set of pictures (prepared_image_set.h), however many
// rows name them; a batch is those rows of the set, changed and scaled by the
// piece the image batcher reads with (prepared_image_rows.h), so a table with
// the files of a set gives that set's batches bit for bit.
//
// What a picture is, its size and the steps done to it, are the run's
// (TrainingConfiguration: the Resize and the image steps between Data Input and
// Data Split), so Compile knows a row without reading a file.

#include "part_reader.h"

#include <memory>

namespace cyxwiz {

// Relative names lie in PartSource::folder. Throws when the run gives no size.
std::unique_ptr<PartReader> MakePictureReader(const PartSource& source);

}  // namespace cyxwiz
