# chain@w locality, cmp pixel val (354 events, F3 thr 0.1, 11818 hits/event)

Job 36884114 (CPU, c1022, 4.6 min), commit 4e4b090, script studies/sfc/run_metrics_f3.py. Keys = the training keys
(phi; hepattn.utils.sfc.sfc_field as computed in data.py) cast to fp32, stable argsort; cyclic gaps as in the CPU study.

## Check vs the CPU study (49 val events, studies/sfc/README): all within 0.01 except phi@64 (+0.012)

| order | w | CPU study | here (354 events, study cuts) | diff |
|---|---|---|---|---|
| phi | 32 | 0.12 | 0.120 | 0.000 |
| phi | 64 | 0.47 | 0.482 | +0.012 |
| phi | 128 | 0.93 | 0.935 | +0.005 |
| phi | 512 | 0.997 | 0.997 | 0.000 |
| band0p5 pair | 16 | 0.93 | 0.929 | -0.001 |
| band0p5 pair | 32 | 0.993 | 0.994 | +0.001 |
| band0p5 pair | 64 | 0.997 | 0.997 | 0.000 |
| hilbert7 | 64 | 0.76 | 0.761 | +0.001 |
| hilbert7 | 512 | 0.92 | 0.918 | -0.002 |

phi@64 is the steepest point of the phi curve (0.12 -> 0.48 -> 0.94 from w 32 to 128), so a 0.01 shift is within
event-sample noise (49 vs 354 events); every other entry agrees to <= 0.005. A single band order alone tops out at
~0.87-0.88 (tracks crossing a band edge); the half-shifted partner closes that (pair 0.994 at w 32).
Note: the metric uses cyclic gaps; the band / Hilbert runs train without wrap, which can only change tracks that
straddle the sequence ends (eta = +-4 edges, essentially none in |eta| < 2.5).


## cuts 'study': pT > 0.6, |eta| < 4.0, >= 3 kept hits (1755 tracks/event)

| order | chain@16 | chain@32 | chain@64 | chain@128 | chain@256 | chain@512 | gap median | gap p90 |
|---|---|---|---|---|---|---|---|---|
| phi | 0.019 | 0.120 | 0.482 | 0.935 | 0.994 | 0.997 | 19 | 44 |
| sfc_band0p5 | 0.753 | 0.859 | 0.866 | 0.868 | 0.873 | 0.881 | 2 | 7 |
| sfc_band0p5_sh | 0.760 | 0.859 | 0.865 | 0.868 | 0.872 | 0.879 | 2 | 7 |
| sfc_hilbert7 | 0.522 | 0.662 | 0.761 | 0.831 | 0.883 | 0.918 | 1 | 14 |
| band0p5 pair | 0.929 | 0.994 | 0.997 | 0.998 | 0.998 | 0.998 | 2 | 5 |

chain@64 / chain@512 by pT (study cuts)

| order | pT 0.6-1.0 | pT 1.0-2.0 | pT 2.0-4.0 | pT 4.0-10.0 | pT 10.0-1000000000.0 |
|---|---|---|---|---|---|
| phi @64 | 0.227 | 0.763 | 0.986 | 0.988 | 0.969 |
| phi @512 | 0.996 | 0.998 | 0.999 | 0.997 | 0.998 |
| sfc_band0p5 @64 | 0.863 | 0.870 | 0.874 | 0.865 | 0.850 |
| sfc_band0p5 @512 | 0.879 | 0.883 | 0.888 | 0.879 | 0.874 |
| sfc_band0p5_sh @64 | 0.864 | 0.869 | 0.864 | 0.867 | 0.848 |
| sfc_band0p5_sh @512 | 0.878 | 0.883 | 0.877 | 0.878 | 0.862 |
| sfc_hilbert7 @64 | 0.734 | 0.790 | 0.820 | 0.813 | 0.778 |
| sfc_hilbert7 @512 | 0.909 | 0.928 | 0.939 | 0.937 | 0.928 |
| band0p5 pair @64 | 0.996 | 0.998 | 0.999 | 0.998 | 0.997 |
| band0p5 pair @512 | 0.998 | 0.999 | 0.999 | 0.999 | 0.999 |

## cuts 'cmp': pT > 0.6, |eta| < 2.5, >= 3 kept hits (1751 tracks/event)

| order | chain@16 | chain@32 | chain@64 | chain@128 | chain@256 | chain@512 | gap median | gap p90 |
|---|---|---|---|---|---|---|---|---|
| phi | 0.019 | 0.120 | 0.482 | 0.935 | 0.994 | 0.997 | 19 | 44 |
| sfc_band0p5 | 0.753 | 0.859 | 0.866 | 0.869 | 0.873 | 0.881 | 2 | 7 |
| sfc_band0p5_sh | 0.759 | 0.859 | 0.865 | 0.868 | 0.872 | 0.879 | 2 | 7 |
| sfc_hilbert7 | 0.522 | 0.662 | 0.761 | 0.831 | 0.883 | 0.918 | 1 | 14 |
| band0p5 pair | 0.929 | 0.994 | 0.997 | 0.998 | 0.998 | 0.998 | 2 | 5 |

chain@64 / chain@512 by pT (cmp cuts)

| order | pT 0.6-1.0 | pT 1.0-2.0 | pT 2.0-4.0 | pT 4.0-10.0 | pT 10.0-1000000000.0 |
|---|---|---|---|---|---|
| phi @64 | 0.226 | 0.763 | 0.986 | 0.989 | 0.969 |
| phi @512 | 0.996 | 0.999 | 0.999 | 0.998 | 0.998 |
| sfc_band0p5 @64 | 0.863 | 0.870 | 0.874 | 0.865 | 0.850 |
| sfc_band0p5 @512 | 0.879 | 0.883 | 0.888 | 0.879 | 0.874 |
| sfc_band0p5_sh @64 | 0.863 | 0.869 | 0.864 | 0.867 | 0.847 |
| sfc_band0p5_sh @512 | 0.877 | 0.883 | 0.877 | 0.878 | 0.861 |
| sfc_hilbert7 @64 | 0.734 | 0.789 | 0.820 | 0.813 | 0.777 |
| sfc_hilbert7 @512 | 0.909 | 0.928 | 0.939 | 0.937 | 0.928 |
| band0p5 pair @64 | 0.996 | 0.998 | 0.999 | 0.998 | 0.997 |
| band0p5 pair @512 | 0.998 | 0.999 | 0.999 | 0.999 | 0.999 |
