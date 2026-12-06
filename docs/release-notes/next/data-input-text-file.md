kind: added
area: main-window
page: main-window/data-input-formats.md

**Data Input** reads one long text as a **Text file**: a `.txt`, a file of plain UTF-8 text with no known extension (such as `enwik8`), or the one file in a ZIP, read in place. It cuts the text into rows of `document_id`, `split` and `text` (**Use the first** N characters, **Piece length**, each row ending at a line end, **Split label**), the table a Text Tokenizer's causal windows read, and shows the row count and first rows before you apply. Bytes that are not UTF-8 stop the load, or are replaced if you choose **Replace them**. Apply and Train read the file the same way; before, a run refused a `.txt` file. The enwik8 example (the Cyx Transformer Decoder lesson) reads the downloaded `enwik8.zip` this way, so it needs no Python preparation step.
