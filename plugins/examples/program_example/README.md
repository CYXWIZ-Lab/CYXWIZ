# Example Program

A plugin that brings a program of its own and starts it, built from the installed CyxWiz plugin SDK
alone. Its panel, **Prime Counter Example**, starts a small program that counts primes in a second
process, shows that it runs, stops it, and reads its answer.

It shows what a plugin with a program needs:

- `plugin.json`: the program under `"programs"` (an id, a name, the file for each system) and the
  `SystemCommands` permission, which the Engine asks the user about;
- the program's files in `programs/<id>/` of the plugin's folder (`CMakeLists.txt` builds it there);
- `PluginContext::GetPrograms()`: start, status, stop, and the data folder the program writes in.

The program is a helper: it ends when the Engine closes. For an editor with its own window, set
`"stays_open": true`.

## Build it against the SDK

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=<the CyxWiz SDK folder>
cmake --build build --config Release
```

The plugin folder is `build/program_example`. Install it with **Plugins > Plugin Manager >
Install...** and tick **Start Programs** when the Engine asks. Open **Prime Counter Example** from the
menu the Plugin Manager lists for it and press **Start**. With the default, 20,000,000, the answer
is 1270607 primes.

## Check it

```sh
cyxwiz-plugin-check build/program_example
```

It loads the plugin as the Engine does and lists the panel and the program (it starts neither).
