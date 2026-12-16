kind: changed
area: install
page: install/add-ons.md

An Engine started with a local or test add-on catalog (`--metadata-root <folder>`, and `--offline`) now passes it to the CyxWiz Installer its **Install add-on...**, **Repair add-on...** and **Uninstall add-on...** buttons and the compute packs' **Open CyxWiz Installer...**, **Install...** and **Update...** open, so an offline or test catalog can be used from inside the Engine. Before, the Engine ignored both and the installer opened on its own catalog. An Engine started without them passes nothing, as before.
