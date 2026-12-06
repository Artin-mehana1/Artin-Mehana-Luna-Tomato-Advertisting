# Artin-Mehana-Luna-Tomato-Advertisting

## Start on Windows

Open PowerShell in this folder and run:

```powershell
cd .\luna-tomato-advertising\luna-tomato-advertising
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe scripts\evaluate.py solutions\best_x.json
```

To search for a better solution:

```powershell
.\.venv\Scripts\python.exe scripts\solve.py --rounds 2 --collect-time 300 --merge-time 600 --workers 2
```

Use `--help` after `solve.py` to see all options. The search duration depends on `--rounds`, `--collect-time`, and `--merge-time`.
