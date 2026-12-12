# Hangs (tune SPEC practice 5): one line per watchdog kill. Same node twice -> EXCLUDE_NODES.

| time | run | segment | job | node | last logged global_step,epoch,batch |
|---|---|---|---|---|---|
| 2026-12-11 17:37 | tuneS6_s42 | fit | job 36855370 | node c1093 | last logged global_step,epoch,batch = 1410,1,701 |
| 2026-12-11 20:05 | tuneS6_s42 | r1 | job 36855371 | node c1091 | last logged global_step,epoch,batch = 2830,3,705 |
