"""
  Dave Skura, 2023

  Chart the results of a query, on a database or on a csv file.
"""
import math
from datetime import datetime
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
from schemawizard_package.schemawizard import schemawiz
from querychart_package.queries import query_csv, run_query, to_number

DATE_FORMATS = ('%m/%d/%Y','%Y-%m-%d','%Y/%m/%d')

def main():
	"""Show two sample charts. No files or database are needed."""
	obj = charter()
	db = obj.schwiz.dbthings.sqlite_db
	db.db_conn_dets.DB_NAME = ':memory:'

	obj.querychart('Each column is a line',db,"""
	SELECT '2023/03/29' as caldt, 10.99 as sales_amt, 8.55 as cost
	UNION
	SELECT '2023/03/30' as caldt, 15.99 as sales_amt, 18.45 as cost
	UNION
	SELECT '2023/03/31' as caldt, 13.99 as sales_amt, 15.35 as cost
	UNION
	SELECT '2023/04/01' as caldt, 17.99 as sales_amt, 19.55 as cost
	""")

	obj.widequerychart('Each row is a line',db,"""
	SELECT 'sales_amt' as legend, 10.99 as "2023/03/29", 15.99 as "2023/03/30", 13.99 as "2023/03/31", 17.99 as "2023/04/01"
	UNION
	SELECT 'cost' as legend, 8.55 as "2023/03/29", 18.45 as "2023/03/30", 15.35 as "2023/03/31", 19.55 as "2023/04/01"
	""")

def to_date(text):
	for date_format in DATE_FORMATS:
		try:
			return datetime.strptime(str(text).strip(),date_format)
		except ValueError:
			pass
	raise ValueError('Not a date: ' + str(text) + '. Use a date like 12/31/2023 or 2023-12-31.')

def print_rows(columns,rows):
	print(','.join(columns))
	for row in rows:
		print(','.join([str(value) for value in row]))
	print()

def has_rows(rows):
	if not rows:
		print('The query returned no rows, so there is nothing to chart')
	return len(rows) > 0

class charter():
	def __init__(self):
		self.schwiz = schemawiz()

	# The first four columns are the task, its start date, its end date and optionally the percent done
	#
	# Stages	start_dt	end_dt	progress_pct
	# ----	--------	-------	------------
	# Thing	01/01/2023	05/30/2023	80
	#
	def progresscsv(self,csv_filename,showquery=''):
		columns, rows = query_csv(self.schwiz,csv_filename,showquery)
		if not has_rows(rows):
			return
		if len(columns) < 3:
			raise ValueError('progresscsv needs a task, a start date and an end date')

		tasks = [(str(row[0]),to_date(row[1]),to_date(row[2]),to_number(row[3]) if len(row) > 3 else 0) for row in rows]
		tasks.sort(key=lambda task: task[1])

		fig, ax = plt.subplots(figsize=(10, 5))
		for i, (name, start, end, percent) in enumerate(tasks):
			days = (end - start).days
			done = 0 if math.isnan(percent) else days * percent / 100
			ax.barh(i,days,left=mdates.date2num(start),color='tab:blue',alpha=0.4)
			ax.barh(i,done,left=mdates.date2num(start),color='tab:blue')

		ax.set_yticks(range(len(tasks)))
		ax.set_yticklabels([task[0] for task in tasks])
		ax.invert_yaxis() # first task at the top
		ax.xaxis_date()
		fig.autofmt_xdate()
		ax.set_ylabel(columns[0])
		ax.set_xlabel('Timeline')
		ax.set_title(csv_filename)
		plt.show()

	#
	# SELECT legend,"2023/03/29","2023/03/30","2023/03/31","2023/04/01" FROM widesales.csv
	#
	# legend    2023/03/29 2023/03/30 2023/03/31 2023/04/01
	# --------- ---------- ---------- ---------- ----------
	# cost      8.55       18.45      15.35      19.55
	# sales_amt 10.99      15.99      13.99      17.99
	#
	def csv_widequerychart(self,csv_filename,query,xlabel='points',ylabel='Amounts'):
		columns, rows = query_csv(self.schwiz,csv_filename,query)
		self.draw_rows(csv_filename,query,columns,rows,xlabel,ylabel)

	#
	# SELECT field,counts FROM fieldcounts.tsv ORDER BY field
	#
	# field	counts
	# id	4079
	# Name	3998
	# CountryCode	232
	#
	def csv_querypiechart(self,csv_filename,query,xlabel='',ylabel=''):
		columns, rows = query_csv(self.schwiz,csv_filename,query)
		rows = [row for row in rows if row[1] is not None]
		if not has_rows(rows):
			return

		fig, ax = plt.subplots(figsize=(6, 3), subplot_kw=dict(aspect="equal"))
		wedges, texts, autotexts = ax.pie([to_number(row[1]) for row in rows],autopct='%.1f%%',textprops=dict(color="w"))
		ax.legend(wedges, [str(row[0]) for row in rows],
							title=columns[0],
							loc="center left",
							bbox_to_anchor=(1, 0, 0.5, 1))
		plt.setp(autotexts, size=8, weight="bold")
		ax.set_title(csv_filename)
		ax.set_xlabel(xlabel)
		ax.set_ylabel(ylabel)
		plt.show()

	#
	# SELECT cal_dt,sales_amt,cost FROM sales.csv ORDER BY cal_dt
	#
	# cal_dt,product,customer,sales_amt,cost
	# 2023/03/29,food,dave,10.99,8.55
	# 2023/03/30,electronics,dave,15.99,18.45
	#
	def csv_querychart(self,csv_filename,query,xlabel='',ylabel='Amounts'):
		columns, rows = query_csv(self.schwiz,csv_filename,query)
		self.draw_columns(csv_filename,query,columns,rows,xlabel,ylabel)

	def tester(self):

			
		# creating the dataset
		data = {'C':20, 'C++':15, 'Java':30,
						'Python':35}
		courses = list(data.keys())
		values = list(data.values())
			
		fig = plt.figure(figsize = (10, 5))
		 
		# creating the bar plot
		plt.bar(courses, values, color ='maroon',
						width = 0.4)
		 
		plt.xlabel("Courses offered")
		plt.ylabel("No. of students enrolled")
		plt.title("Students enrolled in different courses")
		plt.show()

	# The first column is the label and the second is the height of the bar.
	# Give ipagesize to draw at most that many bars in each chart.
	#
	# SELECT cal_dt,sales_amt FROM sales.csv ORDER BY cal_dt
	#
	# Without a csv_filename, the query runs on self.schwiz.dbthings.sqlite_db
	#
	def csv_querybarchart(self,query,csv_filename='',ptitle='',xlabel='',ylabel='',ipagesize=-1):
		if csv_filename != '':
			columns, rows = query_csv(self.schwiz,csv_filename,query)
		else:
			columns, rows = run_query(self.schwiz.dbthings.sqlite_db,query)
		if not has_rows(rows):
			return

		pagesize = ipagesize if ipagesize > 0 else len(rows)
		for first in range(0,len(rows),pagesize):
			page = rows[first:first + pagesize]
			labels = ['' if row[0] is None else row[0] for row in page]
			heights = [to_number(row[1]) for row in page]

			wide = len(page) > 7
			plt.figure(figsize=(14, 5) if wide else (5, 5))
			if len(set(labels)) == len(labels):
				plt.bar(labels,heights,color="red")
			else: # bars with the same label would be drawn on top of each other
				plt.bar(range(len(labels)),heights,color="red")
				plt.xticks(range(len(labels)),labels)
			if max(len(str(label)) for label in labels) * len(labels) > (120 if wide else 40):
				plt.xticks(rotation=45,ha='right') # so that long labels don't overlap
			plt.title(ptitle)
			plt.xlabel(xlabel)
			plt.ylabel(ylabel)
			plt.tight_layout()

		plt.show()

	# widequerychart charts each row as a line
	#
	# SELECT 'sales_amt' as legend, 10.99 as "2023/03/29", 15.99 as "2023/03/30"
	# UNION
	# SELECT 'cost' as legend, 8.55 as "2023/03/29", 18.45  as "2023/03/30"
	#
	# legend    2023/03/29 2023/03/30
	# --------- ---------- ----------
	# cost      8.55       18.45
	# sales_amt 10.99      15.99
	def widequerychart(self,title,db,query,xlabel='points',ylabel='Amounts'):
		columns, rows = run_query(db,query)
		self.draw_rows(title,query,columns,rows,xlabel,ylabel)

	# querychart charts each column as a line, with column 1 as the xaxis
	#
	# SELECT '2023/03/29' as caldt, 10.99 as sales_amt, 8.55 as cost
	# UNION
	# SELECT '2023/03/30' as caldt, 15.99 as sales_amt, 18.45 as cost
	#
	# caldt      sales_amt cost
	# ---------- --------- -----
	# 2023/03/29 10.99     8.55
	# 2023/03/30 15.99     18.45
	#
	def querychart(self,title,db,query,xlabel='',ylabel='Amounts'):
		columns, rows = run_query(db,query)
		self.draw_columns(title,query,columns,rows,xlabel,ylabel)

	def draw_rows(self,title,query,columns,rows,xlabel,ylabel):
		print(query,'\n')
		print_rows(columns,rows)
		if has_rows(rows):
			self.draw_lines(title,columns[1:],[(row[0],row[1:]) for row in rows],xlabel,ylabel)

	def draw_columns(self,title,query,columns,rows,xlabel,ylabel):
		print(query,'\n')
		print_rows(columns,rows)
		if has_rows(rows):
			lines = [(columns[i],[row[i] for row in rows]) for i in range(1,len(columns))]
			self.draw_lines(title,[row[0] for row in rows],lines,xlabel or columns[0],ylabel)

	def draw_lines(self,title,xpoints,lines,xlabel,ylabel):
		"""Draw one line for each (name, values) in lines."""
		xpoints = ['' if point is None else point for point in xpoints] # a blank label
		plt.figure()
		plt.title(title)
		plt.xlabel(xlabel)
		plt.ylabel(ylabel)
		for name, values in lines:
			plt.plot(xpoints,[to_number(value) for value in values],marker='o',label=str(name))

		plt.xticks(xpoints[::len(xpoints) // 10 + 1],rotation=45)

		# Add margins (padding) so that markers don't get clipped by the axes
		plt.margins(0.05)
		plt.legend(loc=0,frameon=True)
		plt.tight_layout()
		plt.show()

	def showcsv(self,csv_filename,showquery=''):
		print_rows(*query_csv(self.schwiz,csv_filename,showquery))

	def demo1(self):
		xpoints = np.array([0, 6])
		ypoints = np.array([0, 250])

		plt.plot(xpoints, ypoints)
		plt.show()

	def demo2(self):
		ypoints = np.array([3, 8, 1, 10])

		# marker ref 
		# https://www.w3schools.com/python/matplotlib_markers.asp
		plt.plot(ypoints, marker = 'X')
		plt.show()

	def demo3(self):
		ypoints = np.array([3, 8, 1, 10])

		#plt.plot(ypoints, 'o:r', ms = 5)
		#plt.plot(ypoints, marker = 'o', ms = 20, mfc = 'r')
		#plt.plot(ypoints, marker = 'o', ms = 20, mec = 'r', mfc = 'r')
		#plt.plot(ypoints, marker = 'o', ms = 20, mec = '#4CAF50', mfc = '#4CAF50')
		#plt.plot(ypoints, marker = 'o', ms = 20, mec = 'hotpink', mfc = 'hotpink')
		#plt.plot(ypoints, linestyle = 'dashed')
		#plt.plot(ypoints, ls = '--')
		#plt.plot(ypoints, linestyle = 'dotted')
		#plt.plot(ypoints, ls = ':')
		plt.plot(ypoints, color = 'r')
		plt.show()

	def demo4(self):
		y1 = np.array([3, 8, 1, 10])
		y2 = np.array([6, 2, 7, 11])

		plt.plot(y1)
		plt.plot(y2)

		plt.show()

	def demo5(self):

		x1 = np.array([0, 1, 2, 3])
		y1 = np.array([3, 8, 1, 10])
		x2 = np.array([0, 1, 2, 3])
		y2 = np.array([6, 2, 7, 11])

		plt.plot(x1, y1, x2, y2)
		plt.show()

	def demo6(self):

		x = np.array([80, 85, 90, 95, 100, 105, 110, 115, 120, 125])
		y = np.array([240, 250, 260, 270, 280, 290, 300, 310, 320, 330])

		font1 = {'family':'serif','color':'blue','size':20}
		font2 = {'family':'serif','color':'darkred','size':15}

		plt.title("Sports Watch Data", fontdict = font1,loc = 'center')
		plt.xlabel("Average Pulse", fontdict = font2)
		plt.ylabel("Calorie Burnage", fontdict = font2)

		plt.plot(x, y)
		plt.grid()
		#plt.grid(axis = 'y')
		#plt.grid(color = 'green', linestyle = '--', linewidth = 0.5)
		plt.show()

	
	def demo7(self):

		#plot 1:
		x = np.array([0, 1, 2, 3])
		y = np.array([3, 8, 1, 10])

		plt.subplot(1, 2, 1)
		plt.plot(x,y)
		plt.title("SALES")

		#plot 2:
		x = np.array([0, 1, 2, 3])
		y = np.array([10, 20, 30, 40])

		plt.subplot(1, 2, 2)
		plt.plot(x,y)
		plt.title("INCOME")

		plt.suptitle("MY SHOP")
		plt.show()

	def demo8(self):
		x = np.array(["A", "B", "C", "D"])
		y = np.array([3, 8, 1, 10])

		#plt.barh(x, y)
		#plt.barh(x, y, height = 0.1)

		#plt.bar(x,y)
		#plt.bar(x, y, color = "red")
		plt.bar(x, y, width = 0.1)

		plt.show()

	def demo9(self):
		y = np.array([35, 25, 25, 15])
		mylabels = ["Apples", "Bananas", "Cherries", "Dates"]
		myexplode = [0.2, 0, 0, 0]

		plt.pie(y, labels = mylabels, explode = myexplode, shadow = True)
		plt.legend(title = "Four Fruits:")
		plt.show()

if __name__ == '__main__':
	main()
