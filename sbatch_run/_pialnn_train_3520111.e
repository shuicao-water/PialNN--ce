Traceback (most recent call last):
  File "/home_data/home/caoshui2024/DeepLearning_BrainMLSR/PialNN/PialNN/train.py", line 58, in <module>
    split_df = pd.read_csv(split_csv)
  File "/home_data/home/caoshui2024/.conda/envs/mri/lib/python3.8/site-packages/pandas/io/parsers.py", line 686, in read_csv
    return _read(filepath_or_buffer, kwds)
  File "/home_data/home/caoshui2024/.conda/envs/mri/lib/python3.8/site-packages/pandas/io/parsers.py", line 452, in _read
    parser = TextFileReader(fp_or_buf, **kwds)
  File "/home_data/home/caoshui2024/.conda/envs/mri/lib/python3.8/site-packages/pandas/io/parsers.py", line 936, in __init__
    self._make_engine(self.engine)
  File "/home_data/home/caoshui2024/.conda/envs/mri/lib/python3.8/site-packages/pandas/io/parsers.py", line 1168, in _make_engine
    self._engine = CParserWrapper(self.f, **self.options)
  File "/home_data/home/caoshui2024/.conda/envs/mri/lib/python3.8/site-packages/pandas/io/parsers.py", line 1998, in __init__
    self._reader = parsers.TextReader(src, **kwds)
  File "pandas/_libs/parsers.pyx", line 361, in pandas._libs.parsers.TextReader.__cinit__
  File "pandas/_libs/parsers.pyx", line 653, in pandas._libs.parsers.TextReader._setup_parser_source
FileNotFoundError: [Errno 2] No such file or directory: './data/subject_split.csv'
