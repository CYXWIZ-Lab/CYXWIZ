## Conditions

A condition compares columns with `=`, `<>`, `<`, `>`, `<=` and `>=`, tests them
with `IS EMPTY` and `IS NOT EMPTY`, and names a list with `IN ('a', 'b')` or
`NOT IN ('a', 'b')`. `AND` binds before `OR`; brackets group. The
[Row Filter dialog](../../../main-window/row-filter-dialog.md) writes it as rows.

## Over recordings or images

Between a Data Input of recordings or images and the Data Split, the rows are
the files of the set, by its index: `"level_db" >= -35 AND "speaker" <> 'theo'`.
Training applies the filter before the split, so a file it leaves out is in no
part. The file stays on disk and in the prepared set, and changing the
condition prepares nothing again. Name single files by `path`, the path inside
the set's folder: `"path" NOT IN ('1/1_theo_2.wav')`.

Compile says how many of how many files each filter left out. A server node has
no index of the files, so such a graph trains in the Engine only.

See [Prepare recordings with a recipe](../../../user-guide/data-studio/sound-recipe.md)
and [Prepare images with the recipe](../../../user-guide/data-studio/image-recipe.md).
