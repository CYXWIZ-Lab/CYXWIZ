kind: changed
area: general
page: main-window/console.md

**Commands answer in tables and say what to type instead.** A command's line now carries its outcome (a dot and a word), the number of rows, how long it took and the time. The rows of `show logs` and the other log queries come back as a table (number, time, level, category, message, plus **Source**, **Code** and **Run** columns when any row has one); the newest 25 rows show and a line above says how many older rows are folded, with **Show all here**. **Open in Logs with this run** joins **Open in Logs** when the rows name one run. An unknown command reads `No command "x". Did you mean <form>? Type help <family> for those commands.`, with the form and the help command as links.
