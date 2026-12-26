"""
  Dave Skura

  Run the queries behind the charts, on a database or on a csv file.
"""
import re
import uuid

def run_query(db,query):
	"""Return the column names and the rows of a query.

	sqlitedave returns a cursor that knows its column names. postgresdave and mysqldave
	return a list of rows, and keep the column names on db.cur.
	"""
	data = db.query(query)
	description = getattr(data,'description',None) or db.cur.description
	return [column[0] for column in description], [tuple(row) for row in data]

def use_table_name(query,csv_filename,tablename):
	"""Put the table name in the query where it names the csv file, with or without its folder."""
	for name in (csv_filename, re.split(r'[\\/]',csv_filename)[-1]):
		pattern = r'(?<![\w.\\/])' + re.escape(name) + r'(?!\w)' # sales.csv is not part of widesales.csv
		newquery, found = re.subn(pattern,tablename,query)
		if found:
			return newquery
	return query

def changed_headings(schwiz):
	"""Return {column name: heading} for the headings schemawizard had to change, such as 2023/03/29."""
	headings = [heading.strip() for heading in next(schwiz.read_csv_rows())]
	return {name: heading for name, heading in zip(schwiz.column_names,headings) if heading not in ('',name)}

def query_csv(schwiz,csv_filename,query=''):
	"""Load a csv file into a temporary table, and return the column names and rows of a query on it.

	The query can use the headings as they are in the file, in double quotes.
	Uses the saved sqlite database, or memory when no database was chosen.
	"""
	db = schwiz.dbthings.sqlite_db
	csv_filename = str(csv_filename)
	in_memory = db.db_conn_dets.DB_NAME == ''
	if in_memory:
		db.db_conn_dets.DB_NAME = ':memory:'

	tablename = 'querychart_' + uuid.uuid4().hex
	try:
		try:
			schwiz.createload_sqlite_from_csv(csv_filename,tablename)
			newquery = use_table_name(query or 'SELECT * FROM ' + csv_filename,csv_filename,tablename)
			changed = changed_headings(schwiz)
			for name, heading in changed.items():
				newquery = newquery.replace('"' + heading + '"','"' + name + '"')
			columns, rows = run_query(db,newquery)
			return [changed.get(column,column) for column in columns], rows
		finally:
			db.execute('DROP TABLE IF EXISTS ' + tablename)
	finally:
		if in_memory:
			db.close()
			db.db_conn_dets.DB_NAME = ''

def to_number(value):
	"""Return a value from a database as a float. Missing values become nan, which charts leave out."""
	return float('nan') if value is None or value == '' else float(value)
