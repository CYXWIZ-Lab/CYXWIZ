---
title: The Query Console
description: Ask questions about the open graph in CyxQL, a small query language over its nodes, links and settings, and read the answers as a table.
type: reference
area: graph-editor
audience: user
status: stable
since: 1.0.7
owner: main-window
last_reviewed: 2026-11-27
related:
  - index.md
  - ../user-guide/graph-editor/node-properties.md
  - ../known-issues.md
redirect_from: []
---

The Query Console answers questions about the graph open in CyxWiz Studio:
which Dense layers have more than 256 units, how many nodes of each type
there are, which Conv2D layers feed a BatchNorm. You write the question in
CyxQL, a query language in the style of Cypher, and the answer comes back as
a table.

The console only reads. It never changes the graph.

## Open it

Click **Query Console** in the sidebar's **Data** group, or choose **View >
Panels > Data > Query Console**. It opens as a tab beside Data Studio.

## Run a query

1. In the **Query** box, type a query. A new console starts with
   `MATCH (n) RETURN n`, which lists every node.
2. Press **Ctrl+Enter**, or choose **Run** in the console's menu bar.
3. Read the answer in the table under the box. The menu bar shows how many
   rows came back and how long the query took, or **Error** when it failed.
   The error text says what is wrong and where.

## The menu bar

| Item | What it does |
| --- | --- |
| **Run** (Ctrl+Enter) | Runs the query in the box |
| **Examples** | Opens **Example Queries**: click one to read it, then **Use This Query** puts it in the box, or **Run** runs it at once |
| **History** | Opens **Query History**: the last 50 queries you ran, newest first; click one to put it back in the box. **Clear History** empties it |
| **Clear** | Empties the box and the answer |
| **Copy Results** | Copies the answer table, tab separated with a header row, so it pastes into a spreadsheet. Shown when there is an answer |

In the box, **Ctrl+Up** and **Ctrl+Down** step through the history. The
history lasts until the Engine closes.

## How a query reads

A query matches a pattern in the graph, can filter the matches, and returns
the values you name:

```text
MATCH (n:Dense) WHERE n.units > 256 RETURN n.name, n.units
```

- `(n)` is any node, and `n` is the name you give it. `(n:Dense)` is a node
  of type Dense. The type names are the ones a `.cyxgraph` file uses, for
  example `Dense`, `Conv2D`, `BatchNorm`, `ReLU`, `Dropout`,
  `MultiHeadAttention`, `DataInput`, `Output`, `Adam`.
- `(a)-[r]->(b)` is a link from `a` to `b`. `<-` follows links backwards,
  and `-[r]-` either way. `-[:ResidualSkip]->` matches one kind of link only.
- `n.name`, `n.type` and `n.id` are the node's name, type and number. Any
  other `n.<setting>` is that node's setting, for example `n.units`,
  `n.rate` or `n.learning_rate`, as Properties lists it. A node without that
  setting gives an empty value.

### Clauses

| Clause | Meaning |
| --- | --- |
| `MATCH` | The pattern to find; several patterns are separated by commas |
| `WHERE` | Keeps the matches for which the condition is true |
| `RETURN` | The columns of the answer; `RETURN *` returns every name you bound. `AS` names a column |
| `ORDER BY` | Sorts the answer; add `DESC` for largest first |
| `SKIP`, `LIMIT` | Leave out the first rows, or keep only so many |

`CREATE`, `DELETE` and `SET` are part of the language, but the console
refuses them: "Query Console is read-only".

### Conditions

Compare with `=`, `<>`, `<`, `<=`, `>`, `>=`; combine with `AND`, `OR`,
`XOR`, `NOT`. Text tests: `CONTAINS`, `STARTS WITH`, `ENDS WITH`. `x IN
["Adam", "SGD"]` tests a list. `IS NULL` and `IS NOT NULL` test for a
missing value. Numbers use `+`, `-`, `*`, `/` and `%`.

### Functions

| Function | Gives |
| --- | --- |
| `type(n)` | The node's type, or a link's kind |
| `id(n)` | The node's or link's number |
| `properties(n)` | All of the node's settings, with its name and type |
| `size(x)` | The length of a list or text |
| `count`, `sum`, `avg`, `min`, `max`, `collect` | Totals over the matches; `collect` gathers the values into a list |

When `RETURN` mixes totals and plain values, the plain values group the
rows. For example, `MATCH (n) RETURN type(n) AS type, count(n) AS count`
gives one row per node type.

### Kinds of link

Every link in a graph is `TensorFlow`, the data path between nodes, both
for links you draw and for links read from a `.cyxgraph` file. The
language also knows `ResidualSkip`, `DenseSkip`, `AttentionFlow`,
`GradientFlow`, `ParameterFlow` and `LossFlow`, but no link has those kinds
today, so a pattern that asks for one (such as the example **Find residual
connections**) finds nothing. A skip connection is a link into an **Add**
or **Concatenate** node; find one with, for example,
`MATCH (a)-[]->(m:Add) RETURN a.name, m.name`.

## Examples

Every node of the open graph, with its type:

```text
MATCH (n) RETURN n.name, type(n) AS type ORDER BY type
```

The layers a Dropout follows, and its rate:

```text
MATCH (a)-[:TensorFlow]->(d:Dropout) RETURN a.name, d.name, d.rate
```

Conv2D, BatchNorm and ReLU in a row:

```text
MATCH (c:Conv2D)-[:TensorFlow]->(bn:BatchNorm)-[:TensorFlow]->(r:ReLU)
RETURN c.name, bn.name, r.name
```

Every optimizer and its learning rate:

```text
MATCH (n) WHERE type(n) IN ["SGD", "Adam", "AdamW", "RMSprop", "Adagrad", "NAdam"]
RETURN n.name, type(n) AS type, n.learning_rate
```

Open a graph such as `examples/cyxgraph/mnist_mlp.cyxgraph` first; a query
on an empty canvas answers **(no results)**.

## Limits

- A query reads the graph as it is on the canvas when you run it, not the
  compiled model.
- `WITH` is accepted but passes every match through unchanged.
- `keys(n)`, `exists(...)` and `count(DISTINCT x)` are accepted but do not
  work yet: the first two give an empty value, and `DISTINCT` is ignored.
- A path of any length, `-[*]->`, follows only one link today. See
  [Known issues](../known-issues.md).

## Related

- [The main window](index.md)
- [Node properties](../user-guide/graph-editor/node-properties.md)
