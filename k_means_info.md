the classes are divided in the following form

Class   delay
C1      <398ps
C2      398 - 482ps
C3      483 - 585ps
C4      586-708ps
C5      >708ps


clusters into 4096 clusters

The K-means code is organized into two model modules:
1. `models/kmeans_cell_delay.py`
2. `models/kmeans.py` (shared engine and net-delay task)


File names are self explanatory

`models/kmeans_cell_delay.py` resolves the shared engine through `paths.py`.
paths.py is a file, that keeps the file paths, so that, if any file error, python can point to that import statement

Hence, any changes in file path, is just to be done in paths.py, and the program handles the rest


results file is not uploaded to git
the f1 scores is 81% for test (Net delay)
the f1 score is 88% for test (Cell delay)

