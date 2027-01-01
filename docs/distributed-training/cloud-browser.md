---
title: See and share your cloud datasets
description: "Use the Cloud Browser to see who can read each of your CyxCloud datasets, share one with a person, make it public, take that back, or delete it."
type: how-to
area: remote
audience: user
status: experimental
since: 1.0.8
owner: remote
last_reviewed: 2026-12-26
related:
  - cloud-datasets.md
  - ../server-and-cloud/cyxcloud/use-cyxcloud.md
  - ../server-and-cloud/cyxcloud/datasets.md
---

Use this to find out who can read a dataset you keep in CyxCloud, and to
change it. Every upload starts private: only you can see that it exists.

## Before you start

- You have a CyxWiz account. Without a sign-in the Cloud Browser shows no
  data, neither yours nor public data; **Sign in** opens the sign-in.
- The dataset is in CyxCloud. The Engine cannot upload yet: use
  `cyxcloud dataset put`, see
  [Use CyxCloud](../server-and-cloud/cyxcloud/use-cyxcloud.md).

## Open the Cloud Browser

Open **Cloud Browser** in the sidebar (**Network** group). The line beside
**Cloud datasets** says how much your account stores and how much it may
store.

**My Datasets** lists your own datasets and those other people share with
you. **Who can see it** says:

| Text | Who can read the data |
| --- | --- |
| Only you | You |
| You and 2 people | You and the people you share it with |
| Shared with you | You, its owner and whoever else it is shared with |
| Everyone, undo for 5 hours | Every signed-in account; you can still take it back |
| Everyone, undo may be over | Every signed-in account; this computer's clock says the 24 hours are over, but CyxCloud's clock counts |
| Everyone with an account | Every signed-in account; it stays public. Also for a dataset that its owner shared with you and made public |
| Not known | The Engine cannot tell: this CyxCloud server is older than the Engine, or newer |

**Trust** says what is known about where the data comes from: **Self** is
your own upload, **Signed**, **Verified** and **Attested** were checked, and
**Unknown source** is data from another account that nobody has checked. Use
that only when you trust the account that uploaded it.

- In **My Datasets** the search looks at names and descriptions. The trust
  list shows one trust level at a time. Clear **Show shared** to see only
  your own datasets.
- The list holds up to 5,000 datasets. With more, a line above it says how
  many are left out; search and filters do not look at those. What others
  share with you is left out first; with an older CyxCloud server it is the
  oldest datasets, your own too.
- Click a column title to sort; click it again to turn the order around, and
  a third time to go back to the server's order.
- **Actions** (or a right-click on the row) opens the row's menu. **View
  details** lists the files. **Verify integrity** compares the file list and
  every file with what CyxCloud recorded at the upload; the data itself is
  checked each time it is read.
- **Use** puts a Data Input for the dataset on the canvas, see
  [Train from a CyxCloud dataset](cloud-datasets.md).

## Share a dataset with one person

1. In **My Datasets**, select **Actions > Who can see it...** on the row.
2. Select **One person I choose**.
3. Type the email address of their CyxWiz account. The Engine looks up
   exactly this address and says so when no account uses it.
4. Choose what they may do: **Download it**, **Train on it**, or both. They
   cannot share it with others.
5. Select **Save**. Repeat the steps for another person.

The window opens once CyxCloud has said who can see the dataset now, which
may have changed on the website since the list was loaded. It also lists the
people you share the dataset with. **Stop sharing**
takes one of them away; **Only me** and **Save** takes all of them away. It
does not take back what they have already downloaded.

## Make a dataset public

1. In **My Datasets**, select **Actions > Who can see it...** on the row.
2. Select **Everyone with an account**.
3. Under **What is it?**, describe the data in 1 to 500 characters. Line
   breaks and tabs become spaces.
4. Choose a **License**: CC0, CC BY 4.0, CC BY-NC 4.0 or MIT.
5. Tick the box that you have the right to share the data and that it holds
   no private details about people.
6. Select **Make public**.

Other people see the name, description, license, size and your username,
never your email address. Data encrypted with your own key cannot be made
public, because nobody else could read it. An account can have 100 public
datasets, unless your server sets another limit.

**You have 24 hours to undo it**: select **Actions > Make private again**.
After that the data stays public, and you cannot take it down. CyxCloud's
clock decides; it says so when the 24 hours are over.

## Delete a dataset

Select **Actions**, then the last item. It asks first and says what will
happen:

- **Delete everywhere**: private data, and data public for less than 24
  hours. It is erased from the website, the Engine, the command line and
  every storage computer. This cannot be undone.
- **Delete**: data you made from files in your Drive on the website. The
  dataset goes and nobody else can read it any more; the files stay in your
  Drive. If **View details** says **Some of its files** beside **In your Drive**,
  the others are erased.
- **Remove from my list**: data public for longer than 24 hours. It leaves
  your list, but stays available to everyone and still counts towards your
  storage.

## Use public datasets

**Public Datasets** lists what people made public, with its description,
license and who shared it. **Use for training** works as for your own data.
**Details** appears when somebody verified the data or when it has an
official page or a paper.

The list shows the newest 500. A line above it says so, because there may be
more. The search finds the rest: CyxCloud looks for your text in the name,
the description and the username of every public dataset, shortly after you
stop typing.

**Report** tells CYXWIZ that a dataset should not be public, for example
because it shows private details about people. One click sends it.

## If something goes wrong

**This CyxCloud server does not support this yet**: the server is older than
this feature. Listing, using and deleting datasets work; sharing by email
and publishing need a newer server.

**No CyxWiz account uses this email**: check the address, or ask the person
which address they signed up with.

**CyxCloud did not answer**: the rows on the screen may be old. Check your
connection, then select **Refresh**.

**CyxCloud did not answer. This may have been done**: you changed something
(published, shared, deleted), and the answer did not arrive in time or the
connection was lost. Select **Refresh** and look at the row before you try
again.

**This data is already public**: it was made public from somewhere else while
the window was open. Nothing changed: it keeps the description and the
license it was given there.

**<name> is public. To take it back, choose Actions > Make private again**:
the dataset was made public from somewhere else, such as the website, while
your list still showed it as private.
