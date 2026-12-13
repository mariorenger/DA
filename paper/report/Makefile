# make figs | pdf | check
ROOT = ../..
figs:
	python3 $(ROOT)/tools/report_diagrams.py
	python3 $(ROOT)/tools/report_figs.py
pdf:
	pdflatex -interaction=nonstopmode main && bibtex main && pdflatex -interaction=nonstopmode main && pdflatex -interaction=nonstopmode main
check:
	python3 $(ROOT)/tools/check_numbers.py
