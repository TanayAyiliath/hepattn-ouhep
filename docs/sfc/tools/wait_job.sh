#!/bin/bash
# wait_job.sh JOBID [LABEL]: block until the job leaves the queue, then print its sacct line (background waiter).
j=$1
until s=$(sacct -n -X -P -j "$j" -o State 2>/dev/null | head -1) && [[ -n $s && ! $s =~ ^(PENDING|RUNNING|REQUEUED|CONFIGURING|COMPLETING|SUSPENDED) ]]; do sleep 120; done
echo "JOB $j ${2:-} ended: $(sacct -n -X -P -j "$j" -o JobName,State,ExitCode,Elapsed,NodeList | head -1)"
