kind: added
area: data-studio
page: user-guide/data-studio/download-a-dataset.md

**Data Input downloads datasets from Kaggle and Hugging Face.** Two new sources in its dialog list a dataset's files from its web address or short name, say how the Data Input reads each one, and download the ones you tick into the project's datasets folder. The first file becomes this Data Input's source, and every other one that a Data Input can read gets one of its own. A ZIP is unpacked; one that cannot be, such as one with a password, is kept as it is, and the dialog says why. `source.json` beside the files records where they came from with each file's SHA-256, and **Download again** gets only what is missing or changed. A download can be cancelled and goes on from where it stopped. A public dataset needs no token; a token goes only to the provider's own address. Before a downloaded file is sent to a server node, the Engine names its licence and asks.
