# Changelog

## Unreleased

- A line chart with a blank label no longer stops with an error.
- A Gantt chart with a missing date names the tasks that need one.

## 2.1.0

### Fixed
- `querychart` and `widequerychart` work with postgresdave and mysqldave connections. Before, only sqlite worked.
- `progresscsv` draws each task from its start date to its end date, with the part that is done. Before, the bars had no dates.
- Gantt charts work with any column names, use the date format you give, and can use all ten colors. Before, the task column had to be called `Task` and the date format was ignored.
- A chart that fails no longer leaves its table in your database. Before, the next chart could read that table instead of its own file.
- Bars with the same label are drawn side by side. Before, they were drawn on top of each other.
- Missing values are left out, and a query with no rows prints a message. Before, both could stop the program with an error.
- `csv_querychart` uses the axis labels you give it.
- Headings such as `2023/03/29` can be used in the query, in double quotes, and are shown on the chart as they are in the file.
- Long labels under bars are turned so they don't overlap.
- A csv file in another folder can be named in the query with or without the folder.
- Each line chart starts empty. Before, when charts were saved to a file, each one also had the lines of the one before.

### Changed
- The package holds only code. Earlier releases also packed sample data, a spreadsheet and a local database. The samples are in the `examples` folder on GitHub.
- csv files are charted in memory when no SQLite database was saved, so you are no longer asked for a database name.
- A Gantt chart with missing columns raises a `ValueError` that names them. Before, it closed the program.
- Long Gantt charts have fewer date labels, so they can be read.
- Needs schemawizard 2.6.2, and versions of matplotlib and pandas that work with numpy 2. pandas is only loaded for Gantt charts.

### Other
- The license is GPL v3.
- New README and tests.
