# Add an input to an SQL step

`sql_inputs.cyxgraph` joins two small made-up tables in an SQL step. A third
table, Regions, waits on the canvas: you add it to the step, without editing
the graph file.

| File | Rows | Columns |
| --- | --- | --- |
| `orders.csv` | 6 | order_id, customer_id, amount |
| `customers.csv` | 4 | customer_id, name, region_id |
| `regions.csv` | 3 | region_id, region |

## Run it

1. Open the graph (**File > Open**).
2. Select **Join**. In Properties, **Inputs** shows *2 of 8 inputs*:
   `orders` from Data Input "Orders" and `customers` from Data Input
   "Customers".
3. Select **Run step**. **Output preview** shows:

   | name | order_count | total |
   | --- | --- | --- |
   | Oak Garden | 1 | 99.0 |
   | Blue Door Cafe | 3 | 52.75 |
   | Hill Street Books | 2 | 48.75 |

## Add the third table

1. On the canvas, drag a link from the output of **Regions** onto Join's
   free pin, the dashed circle under its two inputs. Join gets a third input
   with the link on it, and a new free pin below.
2. Select **Join**. Under **Inputs**, the new row is named `input2`. Type
   `regions` in its field and press **Enter**.
3. Replace the query with this one, which totals the orders of each region:

   ```sql
   SELECT r.region, COUNT(*) AS order_count, SUM(o.amount) AS total
   FROM orders o
   JOIN customers c ON o.customer_id = c.customer_id
   JOIN regions r ON c.region_id = r.region_id
   GROUP BY r.region
   ORDER BY total DESC
   ```

4. Select **Run step**. **Output preview** shows:

   | region | order_count | total |
   | --- | --- | --- |
   | North | 4 | 151.75 |
   | South | 2 | 48.75 |

**Add input** under the list does the same without a link: it makes an empty
input, and you drag a link onto its pin.

## Remove one

1. Under **Inputs**, select **Remove** beside `customers`, the middle one.
   Its pin and link go. `orders` and `regions` keep their links.
2. Press **Ctrl+Z** on the canvas. `customers` is back, with its link.

How inputs work is in
[Add another input](../../../docs/user-guide/data-studio/sql-workbench.md#add-another-input).
