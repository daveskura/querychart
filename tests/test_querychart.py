import sqlite3
from decimal import Decimal

import matplotlib
matplotlib.use('Agg')
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pytest
from sqlitedave_package.sqlitedave import sqlite_db

from querychart_package import querychart
from querychart_package.ganter import gantter
from querychart_package.queries import use_table_name
from querychart_package.querychart import charter

SALES = 'cal_dt,product,sales_amt,cost\n2023/03/29,food,10.99,8.55\n2023/03/30,booze,15.99,\n2023/03/31,food,20.99,2.35\n'
GANTT = 'Job,Team,S,E,Done\na,IT,2022-03-01,2022-03-09,0.5\nb,ENG,2022-03-02,2022-03-12,0.29\nc,IT,2022-03-02,2022-03-04,\n'

@pytest.fixture(autouse=True)
def folder(tmp_path,monkeypatch):
	monkeypatch.chdir(tmp_path)
	monkeypatch.setattr('builtins.input',lambda *a: pytest.fail('asked a question'))
	(tmp_path / 'sales.csv').write_text(SALES)
	(tmp_path / 'gantt.csv').write_text(GANTT)
	plt.close('all')
	yield tmp_path
	plt.close('all')

def lines():
	return {line.get_label(): list(line.get_ydata()) for line in plt.gca().lines}

def bars():
	return [bar.get_height() for bar in plt.gca().patches]

def saved_database():
	obj = charter()
	obj.schwiz.dbthings.sqlite_db = sqlite_db('mine.db')
	return obj

def tables():
	con = sqlite3.connect('mine.db')
	try:
		return con.execute('SELECT name FROM sqlite_master').fetchall()
	finally:
		con.close()

class server_db:
	"""Answers like postgresdave and mysqldave: query returns a list."""
	class cur:
		description = (('d',None),('n',None))
	def query(self,qry):
		return [('a',Decimal('1.5')),('b',None)]

def test_columns_as_lines(capsys):
	charter().csv_querychart('sales.csv','SELECT cal_dt,sales_amt,cost FROM sales.csv ORDER BY cal_dt','day','money')
	drawn = lines()
	assert drawn['sales_amt'] == [10.99,15.99,20.99]
	assert drawn['cost'][0] == 8.55 and drawn['cost'][1] != drawn['cost'][1] # nan
	assert (plt.gca().get_xlabel(),plt.gca().get_ylabel(),plt.gca().get_title()) == ('day','money','sales.csv')
	assert 'cal_dt,sales_amt,cost\n2023/03/29,10.99,8.55\n' in capsys.readouterr().out

def test_rows_as_lines(folder):
	(folder / 'wide.csv').write_text('legend,"2023/03/29","2023/03/30"\ncost,8.55,18.45\nsales,10.99,15.99\n')
	charter().csv_widequerychart('wide.csv','SELECT * FROM wide.csv')
	assert lines() == {'cost': [8.55,18.45], 'sales': [10.99,15.99]}
	assert [label.get_text() for label in plt.gca().get_xticklabels()] == ['2023/03/29','2023/03/30']
	charter().csv_widequerychart('wide.csv','SELECT legend,"2023/03/30" FROM wide.csv')
	assert lines() == {'cost': [18.45], 'sales': [15.99]}

def test_server_database():
	charter().querychart('t',server_db(),'q')
	assert lines()['n'][0] == 1.5 and plt.gca().get_xlabel() == 'd'
	charter().widequerychart('t',server_db(),'q')
	assert lines()['a'] == [1.5]

def test_each_chart_starts_empty():
	for i in range(2):
		charter().csv_querychart('sales.csv','SELECT cal_dt,cost FROM sales.csv')
	assert len(plt.gca().lines) == 1

def test_bars():
	charter().csv_querybarchart('SELECT cal_dt,sales_amt FROM sales.csv','sales.csv','title','x','y')
	assert bars() == [10.99,15.99,20.99] and plt.gca().get_title() == 'title'

def test_bars_in_pages():
	charter().csv_querybarchart('SELECT cal_dt,sales_amt FROM sales.csv','sales.csv',ipagesize=2)
	assert len(plt.get_fignums()) == 2 and bars() == [20.99]

def test_bars_with_the_same_label():
	charter().csv_querybarchart('SELECT product,sales_amt FROM sales.csv','sales.csv')
	assert len({bar.get_x() for bar in plt.gca().patches}) == 3
	assert [label.get_text() for label in plt.gca().get_xticklabels()] == ['food','booze','food']

def test_bars_from_a_database():
	obj = saved_database()
	obj.csv_querybarchart("SELECT 'a' as f, 3 as n UNION SELECT 'b', null")
	assert bars()[0] == 3

def test_pie():
	charter().csv_querypiechart('sales.csv','SELECT cal_dt,cost FROM sales.csv')
	assert [text.get_text() for text in plt.gca().get_legend().get_texts()] == ['2023/03/29','2023/03/31']

def test_no_rows(capsys):
	obj = charter()
	query = 'SELECT cal_dt,cost FROM sales.csv WHERE cost < 0'
	obj.csv_querychart('sales.csv',query)
	obj.csv_widequerychart('sales.csv',query)
	obj.csv_querypiechart('sales.csv',query)
	obj.csv_querybarchart(query,'sales.csv')
	assert capsys.readouterr().out.count('nothing to chart') == 4 and plt.get_fignums() == []

@pytest.mark.parametrize('header,start,end',[('Stages,start_dt,end_dt,progress_pct','01/01/2023','01/11/2023'),('Task,Start,End,pct','2023-01-01','2023-01-11')])
def test_progress(folder,header,start,end):
	(folder / 'p.csv').write_text(header + '\ndev,' + end + ',' + end + ',0\nplan,' + start + ',' + end + ',80\n')
	charter().progresscsv('p.csv')
	whole, done = plt.gca().patches[:2]
	assert whole.get_x() == mdates.date2num(querychart.to_date('2023-01-01'))
	assert (whole.get_width(),done.get_width()) == (10,8)
	assert [label.get_text() for label in plt.gca().get_yticklabels()] == ['plan','dev']

def test_no_table_is_left_behind():
	obj = saved_database()
	obj.showcsv('sales.csv')
	with pytest.raises(Exception):
		obj.csv_querychart('sales.csv','SELECT nope FROM sales.csv')
	assert tables() == []

def test_nothing_is_written(folder):
	obj = charter()
	obj.showcsv('sales.csv')
	obj.showcsv('sales.csv','SELECT cost FROM sales.csv')
	assert sorted(path.name for path in folder.iterdir()) == ['gantt.csv','sales.csv']

def test_file_in_another_folder(folder,capsys):
	(folder / 'sub').mkdir()
	(folder / 'sub' / 'other.csv').write_text(SALES)
	for name in ('sub/other.csv','other.csv'):
		charter().showcsv('sub/other.csv','SELECT count(*) as n FROM ' + name)
		assert 'n\n3\n' in capsys.readouterr().out

def test_table_name():
	assert use_table_name('SELECT * FROM widesales.csv, sales.csv','sales.csv','t') == 'SELECT * FROM widesales.csv, t'
	assert use_table_name('SELECT * FROM "a b.csv"','C:\\x\\a b.csv','t') == 'SELECT * FROM "t"'

def gantt_texts():
	return [text.get_text() for text in plt.gcf().axes[0].texts]

def test_gantt_from_csv():
	gantter().gantt_From_csv('gantt.csv','t','Job','Team','S','E','Done','%Y-%m-%d')
	assert gantt_texts() == ['50%','a','29%','b','0%','c']
	assert [bar.get_width() for bar in plt.gcf().axes[0].patches[3:]] == [8,10,2]

def test_gantt_from_query():
	gantter().gantt_From_sqlcsv('gantt.csv',"SELECT 'My title' as Title,Job,Team,S,E,Done FROM gantt.csv",'%Y-%m-%d')
	assert gantt_texts()[1] == 'a' and plt.gcf()._suptitle.get_text() == 'My title'

def test_gantt_colors(folder):
	rows = ''.join('t,g' + str(i) + ',1/1/2022,1/' + str(i + 2) + '/2022,0\n' for i in range(12))
	(folder / 'many.csv').write_text('Task,Department,Start,End,Completion\n' + rows)
	obj = gantter()
	obj.gantt_From_csv('many.csv')
	assert len(set(obj.barcolors.values())) == 10 and len(obj.bars) == 12
	obj.gantt_From_csv('many.csv')
	assert len(obj.bars) == 12

def test_gantt_long_and_short_projects(folder):
	for end, most in (('12/31/2024',32),('1/1/2022',1)):
		(folder / 'g.csv').write_text('Task,Department,Start,End,Completion\na,IT,1/1/2022,' + end + ',0\n')
		gantter().gantt_From_csv('g.csv')
		assert len(plt.gcf().axes[0].get_xticks()) <= most

def test_gantt_missing_columns():
	with pytest.raises(ValueError,match='`Task`, `Department`'):
		gantter().gantt_From_csv('gantt.csv')

def test_blank_line_label():
	charter().csv_querychart('sales.csv',"SELECT CASE WHEN product = 'food' THEN cal_dt END, sales_amt FROM sales.csv")
	assert lines()['sales_amt'] == [10.99,15.99,20.99]

def test_gantt_names_tasks_without_dates(folder):
	(folder / 'gantt.csv').write_text(GANTT + 'late,IT,2022-03-02,,\n')
	with pytest.raises(ValueError,match='end date: late'):
		gantter().gantt_From_csv('gantt.csv','t','Job','Team','S','E','Done','%Y-%m-%d')

def test_demos(monkeypatch):
	querychart.main()
	gantter().gantt_demo()
	gantter().show_how_to()
	obj = charter()
	for name in ['tester'] + ['demo' + str(i) for i in range(1,10)]:
		getattr(obj,name)()
		plt.close('all')
