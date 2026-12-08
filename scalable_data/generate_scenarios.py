import subprocess

ns = [1, 2, 5, 10, 20, 50, 100, 200]

for n in ns:
    subprocess.run(
        [
            "python3", "create.py", str(n), "both"
        ]
    )