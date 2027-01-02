---
title: Add-ons
description: Install, update, repair and uninstall optional features such as Simulation (MuJoCo) from the CyxWiz Installer or the Engine.
type: how-to
area: install
audience: user
status: experimental
since: 1.0.8
owner: install
last_reviewed: 2027-01-02
related:
  - gpu-packs.md
  - update-and-uninstall.md
  - ../main-window/plugin-manager.md
  - ../user-guide/simulation/graph-simulation.md
redirect_from:
  - ../usage/addons.md
---

Add-ons are optional features delivered as signed packages, the same way as
the GPU packs, but they add a feature instead of a compute device. The first
one is **Simulation (MuJoCo)**: MuJoCo environments, the 3D viewport and the
Environment Library.

An add-on needs no device check. It is ready when the Engine next starts.

Each add-on is shown under the name and description its plugin declares: the
signed package carries them.

## Installing one

In the CyxWiz Installer, open **Individual components**. The **Add-ons**
heading sits below the compute cards.

1. Tick **Simulation (MuJoCo)**. The profile becomes **Custom**, and the add-on
   appears in the installation summary. Packs the profile already included
   stay selected.
2. Choose **Review & install**, then **Apply changes**.

An add-on that needs another one selects it too: see
[Add-ons that need another add-on](#add-ons-that-need-another-add-on).

Neither **Recommended** nor **CPU only** installs an add-on: you choose it.
**CPU only** never removes an installed add-on.

**Check for updates** (**Refresh catalog** in a fresh installation) keeps your
ticks. Only an add-on or GPU pack that can no longer be installed loses its
tick, and so does one the catalog now lists in another version; its card shows
what is offered, or why it cannot be ticked.

From the Engine, **Preferences > Devices > Installed packs > Add-ons > Install add-on...**
opens the installer with the add-on ticked.

An Engine started with a local or test catalog
(`cyxwiz-engine --metadata-root <folder>`, with `--offline` for packages from
that folder only) gives the installer it opens the same catalog: its
**Install add-on...**, **Repair add-on...** and **Uninstall add-on...**
buttons, and the compute packs' **Open CyxWiz Installer...**, **Install...**
and **Update...**, pass `--metadata-root <folder>` (and `--offline`) on. A relative
folder is taken from the folder the Engine was started in. An Engine started
without them passes nothing, and the installer uses its own catalog.

## What the card tells you

| Status | Meaning |
| --- | --- |
| Optional / Selected | Offered by the signed catalog; ticked or not |
| Installed | The Engine loads it at start, after checking every file against its signed package. To turn it off for a while, use [Apps > Plugin Manager](../main-window/plugin-manager.md) |
| Damaged | A file of the installed add-on differs from its signed package (changed, missing, or one more), so the Engine does not load it. Tick it in the installer (it reads **Repair selected**) to put the signed files back. When it cannot be repaired now, the card says why |
| Update available | A newer signed package exists; tick the add-on to install it |
| Update blocked | The catalog offers an older or conflicting package, or one built for another CyxWiz Engine release; the installed one stays |
| Comes with the Engine update | The CPU Engine update in this installation reinstalls it for the new release; nothing to tick |
| CPU Engine update available | In the Engine: the Installer reinstalls it with the available CPU Engine update |
| After the Engine update | Not installed while a CPU Engine update is pending: install the update first, then add it |
| Needs Engine update | It is built for another CyxWiz Engine release: update the CPU Engine first, then add it |
| Needs reinstall | It was installed for another CyxWiz Engine release, so the Engine no longer loads it. Tick it to install the version for this release, or uninstall it |
| Unavailable | Its signed details could not be verified, the release does not offer it, or an add-on it needs cannot be installed. The card says which |
| Not published | No signed package for this platform and release (macOS and Linux today) |

The card shows the version, the download size, what the add-on requires (the
CPU Engine, then any other add-on by name), and the third-party licences the
package includes (for MuJoCo: MuJoCo by Google DeepMind, Apache-2.0, and the
Gymnasium task models, MIT). Third parties the installer has no wording for
are counted, the first three by the name the signed package gives them. The
licence files are in the package's
`THIRD_PARTY_LICENSES` folder; the package's `LICENSE` file is the add-on's
own licence (for Simulation (MuJoCo): Apache-2.0). In the Engine, **Details** lists the pack id,
the plugin id, the CPU Engine it is built for and the licence files.

An installed add-on's card also checks its files against the signed package,
with the installation's own trust file (the one the Engine checks with when it
loads the add-on). In the Engine this runs in the background: the card says
*Checking its files against the signed package...* until it is done, then
**Details** lists **Files** and **Checked**. When the trust file cannot be read
the card says so and the add-on is not called damaged.

## Add-ons that need another add-on

An add-on can need another one to work. The **Requires** part of its card
names it, after the CPU Engine. In the examples here, an add-on called World
Editor needs one called Robot Worlds.

When you tick World Editor:

- Robot Worlds is selected with it, and so is any add-on that Robot Worlds
  needs in turn. The card says *Installs together with Robot Worlds, which it
  needs.*
- The box of Robot Worlds is held: it is ticked and faded, and you cannot
  untick it. Its card says *Selected because World Editor needs it. To leave
  it out, untick World Editor first.*
- The installation summary lists *Robot Worlds (needed by World Editor)*. The
  list is in install order: a needed add-on installs first, and if it fails,
  the add-on that needs it is not installed.

When you untick World Editor, Robot Worlds is unticked with it, unless you
ticked Robot Worlds yourself.

A needed add-on that is installed already is not downloaded again. When it is
damaged, has an update, or was installed for another CyxWiz Engine release,
it is repaired, updated or reinstalled in the same run.

A needed add-on comes from the same signed release as the one that needs it,
or is installed already. A plugin in a plugin folder does not count, even with
the same id.

When a needed add-on cannot be installed, the add-on that needs it cannot be
ticked either. Its card names the missing one and says why, for example that
the current signed release does not offer it, or that it is damaged and the
catalog has no package that can repair it.

A package names the add-ons it needs, not their versions. The Engine checks
the versions when it starts: an add-on whose need is not met does not start,
and the [Plugin Manager](../main-window/plugin-manager.md) shows the reason.

## When the CPU Engine is updated

An add-on is built for one CPU Engine release. An update of the CPU Engine
also installs the new release's version of every installed add-on: the
installation summary lists it as reinstalled for the new CPU Engine, **What
will be installed** on the **Workloads** tab lists it in every profile, and its
card reads **Comes with the Engine update**. When the new release has no
version of an add-on yet, a warning at the top of the summary and on its card
says the Engine will stop loading it; after the update its card shows
**Needs reinstall** and keeps **Uninstall add-on**.

When the new version of an installed add-on needs one you do not have, the
update installs that one too. When an add-on it needs has no version for the
new release yet, or the new versions need each other in a circle, the update
does not reinstall it either: the warning counts it and says why, and its card
names the add-on that is missing. In a circle nothing is missing: the card says
that the add-ons need each other, and names them.

An add-on that is not installed cannot be added in the same run as a CPU
Engine update: its card reads **After the Engine update** and cannot be
ticked. Install the update, then open the installer again to add it. In
recovery the installer changes nothing, so no card shows these states.

## When an add-on is damaged

Each time the Engine starts, it checks an installed add-on's files against
the package's signed file list before loading it. A file that was changed,
removed or added stops the load:

- the log says *Add-on Simulation (MuJoCo) was not loaded:* and names the
  file, for example `bin\mujoco.dll does not match its signed package`;
- **Apps > Plugin Manager** ([Plugin Manager](../main-window/plugin-manager.md)) shows the add-on as **Not loaded** with
  *Signed add-on, check failed at start*, what differs under **Details**, and
  **Repair add-on...**;
- its card in **Preferences > Devices > Installed packs** and in the installer reads
  **Damaged**.

To repair it:

1. In the Engine, choose **Repair add-on...** on the Plugin Manager card or
   on the add-on's card. The CyxWiz Installer opens with the add-on ticked
   (**Repair selected**). In the installer alone, tick the **Damaged** card.
2. Close the CyxWiz Engine: the installer does not change an installation
   while its Engine is open (it says *CyxWiz is in use*).
3. Choose **Review & repair**, then **Apply changes**. The installer puts the
   signed files back from the signed package; your graphs and projects are
   not touched.
4. Start the Engine again. The Plugin Manager card reads *Signed add-on,
   verified at start*.

When the catalog has no package to repair it from, or an add-on it needs
cannot be installed, the card still reads **Damaged**, says why it cannot be
repaired now (for example that the catalog offers an older version) and offers
no repair. You can still uninstall it. When the catalog has a newer version
that can be installed, the card reads **Update available**: the update replaces
the damaged files.

A verified add-on's Plugin Manager card shows *Signed add-on, verified at
start* and its package version; **Details** lists the pack, how many files
were checked and how long it took, and the CPU Engine it is built for. A
plugin from a plugin folder shows *Developer plugin, not signed*.

## Uninstalling one

In the installer, **Uninstall add-on** on the card asks to confirm, then
removes the add-on's files and its downloaded package. Your projects are not
changed. In the Engine, **Uninstall add-on...** opens the installer at that
confirmation; the Engine stops loading it at its next start.

When an installed add-on needs the one you uninstall, both go. The
confirmation **Uninstall Robot Worlds?** names them, and **Uninstall both**
removes the one that needs the other first. When more than two go together,
the button reads **Uninstall all 3** (or their number). If one cannot be
removed, the installer stops there, names the one whose removal did not finish
and says what is still installed.
Uninstalling World Editor alone leaves Robot Worlds installed.

## Limits

- An add-on is built for one CyxWiz Engine/CPU base. A different base shows
  **Needs Engine update**.
- The check proves the files match the signed package kept in the
  installation. It does not stop someone who can change your user folders
  from changing that package's keys too.
- A package published for another CyxWiz release does not verify for this
  one. Its signed details cannot be read, so it is listed under the compute
  components as an unavailable package, not as an add-on.
