# Setup

| Item | Value |
|---|---|
| Date of the runs | 28 November 2026 |
| Platform | Google Colab (free tier), CPU runtime |
| Operating system | Linux-6.6.159+-x86_64-with-glibc2.39 |
| Python | 3.13.18 |
| CPU | Intel(R) Xeon(R) CPU @ 2.20GHz, 2 vCPUs, 12 GB RAM |
| GPU | None (Colab CPU runtime; the code runs on CPU) |
| numpy | 2.4.6 |
| scipy | 1.16.3 |
| torch | 2.14.1+cpu |
| matplotlib | 3.10.0 |
| pandas | 2.2.3 (only for collect_results.py / make_figure.py) |
| Pillow | 11.3.0 (only for the grayscale check in make_figure.py) |

## Environment

A fresh Colab notebook was used as the clean environment. The full package list of that environment was saved with
`pip freeze > requirements.txt`. The authors' original `requirements.txt` is kept as `requirements_original.txt`. It does not install on Python 3.13 (see NOTES.md, Attempt 1).

The code itself imports only numpy, scipy, torch and matplotlib. All four are preinstalled on Colab, so no installation step is needed there.

## Seeds

Seeds 0, 1 and 2, set through the `SEED` environment variable (see NOTES.md, Fix 3). Seed 0 equals the authors' original fixed seeds.
