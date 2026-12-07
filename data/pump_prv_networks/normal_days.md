# Pump + PRV networks: nodal demand and normal days

Written by `scripts/data/build_pump_prv_networks.py` (its docstring states the rule). 7 days per run; pressure at the junctions serving an address against Kentucky's 30-150 psig (21.09-105.46 m). `normal` = no unbalanced or disconnected solve, >= 98% of served junction-hours in the band on every day with none negative, and no tank emptied, each tank ending the last day within 5% of its range of its start.

| network | demand | T, L/s | zero-demand junctions | served in band, worst day | negative served junctions | tanks emptied | worst last-day tank drift | pumps never on | warnings | normal |
|---|---|---|---|---|---|---|---|---|---|---|
| ky6 | published | 71.80 | 45 | 0.998 | 1 | 1 of 3 | 67.4% | 0 of 2 | 0 | NO |
| ky6 | assigned | 71.80 | 0 | 0.998 | 1 | 1 of 3 | 68.0% | 0 of 2 | 190 | NO |
| ky9 | published | 58.75 | 212 | 0.532 | 777 | 11 of 15 | 33.1% | 0 of 17 | 37447 | NO |
| ky9 | assigned | 58.75 | 0 | 0.653 | 673 | 11 of 15 | 6.6% | 0 of 17 | 37329 | NO |
| ky10 | published | 94.72 | 49 | 0.836 | 302 | 11 of 13 | 24.2% | 0 of 13 | 112 | NO |
| ky10 | assigned | 94.72 | 0 | 0.859 | 142 | 9 of 13 | 32.6% | 0 of 13 | 247 | NO |
| ky11 | published | 76.54 | 108 | 0.874 | 50 | 13 of 28 | 62.5% | 0 of 21 | 2662 | NO |
| ky11 | assigned | 76.54 | 0 | 0.866 | 21 | 11 of 28 | 62.1% | 0 of 21 | 124 | NO |
| ky12 | published | 60.04 | 101 | 0.954 | 35 | 3 of 7 | 13.7% | 1 of 15 | 77 | NO |
| ky12 | assigned | 60.04 | 0 | 0.966 | 45 | 1 of 7 | 50.7% | 1 of 15 | 55 | NO |
| ky15 | published | 64.72 | 94 | 0.707 | 224 | 5 of 8 | 77.0% | 0 of 13 | 50924 | NO |
| ky15 | assigned | 64.72 | 0 | 0.753 | 223 | 5 of 8 | 62.0% | 0 of 13 | 48224 | NO |
