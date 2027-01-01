# Which readings of a pump are odd

**Graph:** `odd_readings.cyxgraph`. **Guide:**
[Train a model to give its own input back](../../../docs/user-guide/training/learn-the-input-itself.md).

Six sensors read a water pump. Most rows are normal, and nobody has marked the odd
ones. The model reads a row, passes it through a layer of two numbers, and has to
give the row back. Trained on normal rows only, it learns how the six readings
belong together. A row that does not fit comes back badly, so its error puts it on
top of the list.

```
Data Input (the readings) -> Data Split -> Data Loader --Data--> Normalize --+--> Dense 16 -> Tanh -> Dense 2
                                                                             |      -> Dense 16 -> Tanh -> Dense 6 --> MSE Loss -> Adam
                                                                             |                                            ^
                                                                             +------------------Targets-------------------+
```

One wire goes to the model and one to the loss's **Targets**. **Labels** of the Data
Loader has no wire. **Normalize** brings every sensor to one scale from the Train
rows, and its values are what the model reads and what it must give back.

## The data

`examples/datasets/tiny_pump_readings.csv`: 2000 rows in the order of time.

| current | flow | pressure | vibration | bearing | casing | state |
| --- | --- | --- | --- | --- | --- | --- |
| 8.24 | 126.01 | 2.79 | 2.20 | 46.64 | 51.06 | normal |
| 4.13 | 42.54 | 1.16 | 0.82 | 41.34 | 44.62 | normal |
| 5.55 | 86.34 | 1.73 | 1.56 | 43.54 | 41.96 | normal |

- The pump's speed and the warmth of the room drive all six readings. No sensor
  reads those two, and the layer of two numbers leaves just room for them.
- The first 1600 rows are normal. Among the last 400 are 40 odd ones, one in ten: a
  blocked outlet, a dry bearing, a worn impeller, a stuck sensor.
- Every odd reading stays inside the range its sensor has on normal rows. The data is
  made that way on purpose: a limit on each sensor cannot find these rows.
- **state** says which rows are odd. It is the Data Input's Label column, which keeps
  it out of the model. Nothing in the run reads it. It is there to check the result.
- A program makes the readings (`examples/datasets/make_tiny_pump_readings.py`), so
  there is no licence to follow but the repository's.

The Data Split does not shuffle: 1400 rows for Train and 200 for Validation, all
normal, and the last 400 for Test.

## Run it

1. Open the graph (**File > Open**, or the Asset Browser).
2. Select **Train** (F5). It runs 40 epochs of 44 batches: about 3 seconds on a
   laptop's CPU.
3. Select **Run Test**.
4. Open **Results > Test > Errors**: the rows with the largest error come first, each
   with the sensors that are furthest off. Select a row to see all six beside what the
   model gave back. The table `test_predictions` holds every row's `row_error`, to sort
   or to join with the readings by `row_id`. The tab counts rows from 1 and `row_id` from
   0: row 1993 is `row_id` 1992.

## What to expect

How many of the rows on top of the list are odd. 40 of the 400 Test rows are:

| Rows from the top | 10 | 20 | 40 | 60 |
| --- | --- | --- | --- | --- |
| The model, seed 7 | 10 | 20 | 37 | 40 |
| The model, seed 1 | 10 | 20 | 37 | 40 |
| The model, seed 2 | 10 | 20 | 37 | 40 |
| Largest single reading | 0 | 1 | 6 | 7 |
| Luck | 1 | 2 | 4 | 6 |

- **Luck** is a list in any order: one row in ten is odd.
- **Largest single reading** sorts by how far the most unusual sensor of a row is from
  its mean. It finds 6 of the first 40, little more than luck, because of how the data is made.
- The mean **Row error** of a normal row is 0.06, and of an odd one 0.34. That is in
  the scale of Normalize, where a sensor's spread on the Train rows is 1.

The five rows on top, from seed 7:

| row_id | row_error | current | flow | pressure | vibration | bearing | casing | state |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1992 | 0.673 | 8.58 | 127.8 | 1.34 | 2.15 | 51.02 | 54.86 | odd |
| 1862 | 0.539 | 4.52 | 69.21 | 1.31 | 1.91 | 47.32 | 36.51 | odd |
| 1684 | 0.516 | 10.53 | 106.62 | 3.74 | 2.42 | 51.03 | 62.24 | odd |
| 1718 | 0.515 | 7.1 | 66.71 | 1.36 | 1.27 | 33.22 | 32.14 | odd |
| 1703 | 0.462 | 5.92 | 96.65 | 1.9 | 2.16 | 61.35 | 52.76 | odd |

Another machine gives slightly other figures.

## Limits

- These readings are made up, and their faults are plain once the readings are seen
  together. The numbers say that the graph works, not how well it does on your machine.
- The list has no line under which a row is normal. Here 40 rows are odd by design.
  On your data, check the top of the list by hand.
- The model only knows what Train held. A normal way to run that Train never saw gets
  a large error too, and odd rows in Train teach the model to accept them.

## Try

- Set the **Units** of the narrow layer to 1. One number cannot hold both the speed and
  the warmth of the room, and fewer odd rows come to the top.
- Set them to 8. The model can now hand a row on as it is, and Compile says so.
- Use your own table: a CSV of numbers with rows you trust first. Choose it on the Data
  Input, and set the units of the last layer to its number of columns.
