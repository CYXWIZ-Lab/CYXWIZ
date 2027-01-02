kind: added
area: extending
page: install/add-ons.md

**An add-on can need another add-on, and the CyxWiz Installer keeps them together.** The signed add-on package now carries the ids its plugin lists in `dependencies` (`plugin_requires`). Ticking an add-on also selects every add-on it needs, and holds their boxes until you untick the add-on that needs them; the card and the installation summary say why, and a needed add-on installs first. Uninstalling an add-on that another installed one needs uninstalls both, after a confirmation that names them. An add-on whose needed add-on is not offered cannot be ticked, and its card says which one is missing. **Check for updates** removes the tick of an add-on that can no longer be installed, so it does not hold up the other changes. Before, such an add-on installed alone and then did not start in the Engine.
