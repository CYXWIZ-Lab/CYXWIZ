kind: added
area: deployment
page: concepts/model-formats.md

**A package says what it needs.** A `.cyxmodel` now lists the nodes, the settings and the weight types it uses. A version of CyxWiz that lacks one of them refuses the package and names the missing part ("... It was probably saved by a newer version. Update CyxWiz to open it.") instead of building another model or stopping with a technical message. Packages saved before open as they did.
