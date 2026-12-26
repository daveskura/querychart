# querychart

Turn SQL queries and csv files into line, bar, pie and Gantt charts, with [matplotlib](https://matplotlib.org).

```
pip install querychart_package
```

To see two sample charts:

```
py -m querychart_package.querychart
```

On Linux and Mac, use `python3` in place of `py`.

## Chart a csv file

Write a query with the file name where the table name would go. The first column is the x axis, and each other column is a line.

```python
from querychart_package.querychart import charter

charter().csv_querychart('sales.csv', 'SELECT cal_dt, sales_amt, cost FROM sales.csv ORDER BY cal_dt')
```

The sample files used here are in the [examples folder](https://github.com/daveskura/querychart/tree/main/examples) on GitHub.

| Method | Chart |
| --- | --- |
| `csv_querychart(csv_filename, query, xlabel, ylabel)` | A line for each column |
| `csv_widequerychart(csv_filename, query, xlabel, ylabel)` | A line for each row. The first column is its name |
| `csv_querybarchart(query, csv_filename, title, xlabel, ylabel, pagesize)` | Bars: the first column is the label, the second the height. `pagesize` is the most bars in one chart |
| `csv_querypiechart(csv_filename, query)` | Pie: the first column is the label, the second the size |
| `progresscsv(csv_filename)` | Progress bars on a timeline. The columns are task, start date, end date and percent done (0 to 100) |
| `showcsv(csv_filename, query)` | Prints the rows, with no chart |

Labels, `pagesize` and the query in `showcsv` are optional.

The file is loaded into a temporary SQLite table, which is removed again. If you saved a SQLite connection with [sqlitedave](https://pypi.org/project/sqlitedave-package/) that database is used, and otherwise memory.

## Chart a database query

`querychart` draws a line for each column, and `widequerychart` a line for each row. Both take a connection from sqlitedave, [postgresdave](https://pypi.org/project/postgresdave-package/) or [mysqldave](https://pypi.org/project/mysqldave-package/).

```python
from postgresdave_package.postgresdave import postgres_db
from querychart_package.querychart import charter

charter().querychart('Sales', postgres_db(), 'SELECT cal_dt, sales_amt, cost FROM sales ORDER BY cal_dt')
```

## Gantt charts

```python
from querychart_package.ganter import gantter

gantter().gantt_demo()

gantter().gantt_From_csv('sampledata.csv', 'My project', 'Task', 'Stream', 'Start_dt', 'End_dt', 'Completionpct', '%m/%d/%Y')
```

After the title come the names of the columns with the task, group, start date, end date and completion (0.0 to 1.0), then the [date format](https://docs.python.org/3/library/datetime.html#format-codes).

`gantt_From_sqlcsv(csv_filename, query, date_format)` does the same from a query. Its columns are title, task, group, start date, end date and completion, in that order.

## Save a chart

Charts open in a window. To write them to a file instead, choose the `Agg` backend first:

```python
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from querychart_package.querychart import charter

charter().csv_querychart('sales.csv', 'SELECT cal_dt, cost FROM sales.csv')
plt.savefig('sales.png')
```

## If a chart package fails to load

A message such as `numpy.core.multiarray failed to import` or `numpy.dtype size changed` means matplotlib or pandas is older than numpy. Update them:

```
py -m pip install --upgrade querychart_package
```

## Tests

```
pip install . pytest
pytest
```

## License

[GPL v3](https://github.com/daveskura/querychart/blob/main/LICENSE). The Gantt chart is based on [this article](https://towardsdatascience.com/gantt-charts-with-pythons-matplotlib-395b7af72d72).
