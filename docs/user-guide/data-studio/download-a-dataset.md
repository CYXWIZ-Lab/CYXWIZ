---
title: Download a dataset from Kaggle or Hugging Face
description: List a dataset's files in the Data Input dialog, download the ones you tick into the project, and what to do when the provider refuses.
type: how-to
area: data-studio
audience: user
status: experimental
since: 1.0.8
owner: data-studio
last_reviewed: 2027-01-01
related:
  - bring-in-data.md
  - ../../main-window/data-input-dialog.md
  - ../../main-window/preferences.md
  - ../../about/privacy.md
redirect_from: []
---

Use this when the data you want is published on Kaggle or Hugging Face. The
files are downloaded into your project, and the Data Input then reads them
as files on this computer.

## Before you start

- Open or create a project. The files go into its datasets folder.
- A public dataset needs no token. A Kaggle competition's files, a private
  dataset and a gated one need a token of your own: save it on the
  [Data sources page](../../main-window/preferences.md#the-data-sources-page)
  of Preferences.
- Read the dataset's licence, or the competition's rules, on its page. For a
  competition or a gated dataset, accept them there with your account first.

## Download the files

1. Double-click a **Data Input** node. In **1. Source**, choose **Kaggle** or
   **Hugging Face**.
2. In **Web address or name**, paste the page's address from your browser, or
   type its short name:

   | Source | Short name |
   | --- | --- |
   | Kaggle dataset | `owner/name`, or `owner/name/versions/3` for one version |
   | Kaggle competition | its name alone |
   | Hugging Face dataset | `owner/name`, or `owner/name@revision` for a branch, tag or commit |

   **Read as** says what the text names, and **Token** whether a token is
   saved for this provider.
3. Click **Show files**. The list shows each file's name, its size and what
   the Data Input reads it as. Nothing has been downloaded yet.
4. Tick the files you want. The box in the table's heading ticks every file
   whose name says that it is data the Data Input reads. It leaves out a
   README or a licence, and files of a type that is not known; tick those by
   hand if you want them. A file in a format the Data Input cannot read has
   no usable box.
5. Click **Download**. The dialog shows how far it is. You can close it: the
   download goes on, with a row in **Background Tasks**.
6. When it is done, the dialog shows **This computer** with the first file.
   Check **2. Use the rows as**, then click **Apply** as for any file.

Every other file you ticked gets a Data Input of its own on the canvas, up to
20 of them. Ticked images share one Data Input, on their folder, and so do
ticked recordings. The node you are working on stays selected.

The Data Input takes the files while its dialog is open. If you closed it
during the download, open it again when the row in **Background Tasks** says
**Downloaded**; the further Data Inputs appear then. If the node has got
another source in the meantime, chosen by you or put back by an Undo, that
one stays. The dialog says that the files are here, and **Use the downloaded
files** takes them.

A file whose type is not known, such as a database file, is downloaded into
the folder without a Data Input, and the dialog names it. When it is the only
file you ticked, the dialog opens it as its source.

While a file arrives, its name in the folder ends in `.cyxpart`. A file that
the provider sent packed as a ZIP is unpacked after that. When you cancel
before that is done, the ZIP stays under the file's name, and the next
download goes on with the unpacking. A large `.zip` file of the dataset that
has arrived is not downloaded again either when the Engine or the computer
stops while it is unpacked.

**Cancel download** keeps what has arrived of a file, and the next download
of it, also with **Download again**, goes on from there. When the provider
gives no version of the file to go on from, it starts from zero. Closing the
project or the Engine also stops a download. You can look at the other
provider in between: each one keeps its own address, and the list, your ticks
and what has arrived are still there when you come back.

What has arrived of an unfinished file is deleted when you click **Change
address**, list another dataset, leave the file out of the next download, or
click **Apply** with a source on this computer. That includes what an earlier
session of the Engine left: the dialog finds it when it lists the same
version of the dataset again. What another Data Input of the graph still
keeps to go on from stays until that one gives it up too. While files of the
same version are being downloaded, nothing of that version is deleted.

## Large downloads

A download over your limit (2 GB unless you changed it in **Preferences >
Data sources**) asks once more before it starts. When the provider gave no
size, the download stops at the limit and asks then. After your yes it goes on
from what has arrived.

A download larger than the free space on the disk is refused before it
starts. Files that are here already, and the arrived part of a cancelled one,
do not count.

## Where the files go

Each version of a dataset has a folder of its own in the project:

```text
datasets/kaggle/example-owner--store-sales/3/
    sales.csv
    photos.zip
    photos/
    source.json
```

A Hugging Face folder is named after the first 12 characters of the commit. A
competition has no versions, so its folder is named after the date of its
newest file. A ZIP is unpacked into a folder beside it.

A `.zip` file of the dataset that the Engine cannot unpack is kept as it is,
without a folder, and the files after it are still downloaded. That is a ZIP
that is locked with a password or damaged, or one that holds a link, a name
that is not safe or too long, too many folders inside each other, or the same
name twice. It is also a ZIP that holds more than the Engine unpacks: 1 GB,
or 200 times the ZIP's own size when that is more, and 2 million files and
folders. Upper and lower case count as the same, also in the name of a
folder (`Data` and `data`). The dialog and the row in **Background Tasks**
name such a ZIP and say why; of more than five they give the number. No Data
Input is made for it. When you trust the ZIP, unpack it with another program
and choose its files with **Browse file...**.

The Engine does not download or try such a ZIP again while it is in the
folder unchanged. Delete it there, and the next download fetches it and tries
once more.

`source.json` records the provider, the dataset, the version, the licence,
and each file's path, size, SHA-256 and download time. For a ZIP that could
not be unpacked it also gives the reason. It holds no token and no web
address. The Engine needs that name for itself: when a dataset has a
`source.json` of its own at the top, that file is not listed, and the note
above the list says so. The same goes for names with an ending that the
Engine uses while it works: `.cyxpart`, `.cyxpart.json`, `.cyxzip`,
`.cyxone`, `.cyxagain` and `.cyxunpack`.

When the provider names no licence, or gives a text that is not one short
line, `source.json` has none and the dialog says "licence not named". Read
the licence on the dataset's page then. A licence in a `source.json` that
somebody has edited is read by the same rule.

A `source.json` that a dataset has further down, or in a ZIP, is data like any
other file. The Engine reads where a file came from only in the note that it
wrote itself, in the version's folder. A file of your own that you put into
that folder is not in the note, so the Data Input shows no **From** for it.

## Download again

The Data Input shows **From** with the dataset, its version and the day of the
download. **Download again** gets the same files once more, and keeps the
choices you have made in the dialog, applied or not. A file that is here and
unchanged is not downloaded twice; one that was changed or deleted is. A file
that you deleted from a ZIP's folder comes back from the ZIP, alone, and your
own files in that folder stay.

For one file of a fixed version (a Kaggle version number or a Hugging Face
commit) the Engine asks for that file alone. In every other case it lists the
dataset first, because the list may have changed.

The Engine never downloads again by itself, so a graph opened on another
computer shows that the file is missing until you click the button.

## When the provider refuses

| The dialog says | What to do |
| --- | --- |
| Open or create a project first. | Click **Open project...** |
| Kaggle needs a token of your own. | Create one on Kaggle, under **API**, and save it in Preferences |
| Kaggle did not accept your token. (Hugging Face says the same.) | The token ended or was deleted. Create a new one and save it |
| Kaggle gives these files only to people who have accepted the competition's rules. | Click **Open the rules page**, accept them there, then try again |
| The owner of this dataset gives access on request. | Click **Open the dataset page**, ask for access, and save a token of that account |
| Kaggle shows no public dataset named "..." | Check the name. A private dataset needs your token |
| Kaggle has had too many requests from you. | The Engine has waited once already, or the wait is too long. Try again after the time it names |
| ... was kept as it is. It was not unpacked: ... | The Engine cannot unpack this ZIP, for the reason it names. The other files are not affected. See [Where the files go](#where-the-files-go) for what you can do with it |
| ... was kept as it is. Files missing from its folder could not be put back: ... | The ZIP was unpacked before, and now the Engine cannot unpack it, for the reason it names. What is in its folder stays. The next download tries again. To get a new copy of the ZIP, delete the `.zip` file first |
| Nothing was unpacked from ... | The rest of the message says why. When the disk is full or a file could not be written, free some space and click the button again: the ZIP is still here, so only the unpacking is repeated. A file that the provider sent packed in a damaged ZIP is not kept: click the button again to get it anew |
| From ... this file could not be put back: ... | The disk is full, the file is in use, or a file has the name of one of the ZIP's folders. Rename or move that file, then click the button again |
| The path to ... would be too long for a Data Input to open on this computer. | Move the project to a folder with a shorter path, then try again. Windows opens paths of up to 259 characters; on every system a Data Input takes up to 511 bytes |
| The files ... have the same name on this disk, so only one of them can be here. | This disk does not tell the two names apart. Untick the file it names, or delete the one that is here first |
| On this disk ... is another name of source.json | Untick that file: the Engine's own note has that place |
| ... stopped because of an unexpected fault. | Click the button again. The files that were finished are not downloaded twice |
| The dataset no longer holds every file this Data Input was made from. | The files it still holds are ticked. Click **Download**, or tick others |
| It is not on this computer. (Under **From**.) | Click **Download again** |

Some Hugging Face datasets are built by a Python script. The Engine does not
run downloaded code. It lists the dataset's Parquet copy instead and says so;
when there is no copy, the dataset cannot be downloaded.

## Before a file goes to another computer

Training on a server node sends the Data Input's files to that computer. When
one of them was downloaded from Kaggle or Hugging Face, **Start training**
first asks **Send this file to another computer?** and names the dataset, the
file's place in it and its licence. Two files of one name in different
folders of a dataset are two files, and the question names both. Many
datasets, and most competition data, do not allow a copy
elsewhere. **Read the rules** opens the page. **Cancel** sends nothing.

What is sent is the data that is loaded under the Data Input's name. After an
Undo, or an **Apply** that failed, that can be another file than the one the
node shows, and the question then names the file that is loaded. For a JSON
Lines, plain text or Arrow file the Engine only knows the file the node
shows: after a failed **Apply**, load the right file before you train. A file
of your own in a downloaded version's folder is asked about as well. A file
without a `source.json` above it is asked about when the graph names the Kaggle
or Hugging Face dataset it came from.

The question is asked for every new job. Resuming a job asks only when it
would send a downloaded file you have not allowed for that job in this
reservation, for example because the graph reads another file since.
Nothing asks when you copy a file to CyxCloud or to another place yourself,
so check the licence before you do.

## Related

- The runnable example in `examples/cyxgraph/downloaded_dataset/`: a project
  without its data, whose Data Input fetches one public file with
  **Download again**.
- [The Data Input dialog](../../main-window/data-input-dialog.md)
- [Bring data into Data Studio](bring-in-data.md)
- [The Data sources page of Preferences](../../main-window/preferences.md#the-data-sources-page)
- [What CyxWiz sends over the network](../../about/privacy.md)
