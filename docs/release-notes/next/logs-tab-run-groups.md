kind: changed
area: general
page: main-window/console.md

**The Logs tab groups a run's lines and reads in one line per event.** Every line logged from a task's thread now carries the task, every line a training run logs on its thread carries the run and its device as well, and the list puts a header above them (run id, executor, device, start time) instead of showing **Run** and **Device** columns full of dashes. Rows are one line each, with `key=value` pairs drawn as key and value, identical consecutive lines folded into one row with a count, the time in a fixed-width font and empty cells blank. The details pane groups its fields into When, Where, What and Source. The status line says what is shown in one sentence and keeps the counts in its tooltip. **Show Run and Device columns** in **Actions** brings the two columns back.
