# Sourced at the top of every TPU job (job_tpu_v050.sh, job_tpu_modes_v050.sh). A TPU VM has no --max-run-duration: the
# job carries the self-delete timer, and starts itself again once if the VM reboots:
# - the deadline (first start + MAXMIN minutes) is written once to ~/r030_deadline and the timer sleeps until that
#   time, so a job that is started again does not get a new MAXMIN;
# - a crontab entry (@reboot) runs ~/r030_resume.sh after a boot: it starts the job again from the top, once, with
#   the environment of the first start (ATTEMPT=2, a work directory of its own, the restart stated in the record
#   log). After a second reboot, or past the deadline, it deletes the VM instead;
# - ~/r030_job.pid holds the job's process id for the launcher's watch (launch_tpu_v050.sh asks every 10 minutes
#   whether that process is the job; if it is not, twice in a row, it runs ~/r030_resume.sh itself or deletes the VM).
# Before sourcing: NAME, ZONE, MAXMIN in the environment (the launcher gives them), and
#   GUARD_JOB   this job's path on the VM
#   GUARD_VARS  the names of the variables the job needs when it is started again
# After sourcing: ATTEMPT (1, or 2 after a reboot), selfdel, guard_done (call it when the done marker is written),
# GUARD_NOTE (one line for the job's log: the deadline and what was set up).
# The crontab entry depends on the VM image having cron.
GCLOUD=$(command -v gcloud)
ATTEMPT=${ATTEMPT:-1}
selfdel() { $GCLOUD compute tpus tpu-vm delete $NAME --zone $ZONE --quiet > /dev/null 2>&1; }
guard_done() { touch ~/r030_done; }
[ -s ~/r030_deadline ] || echo $(( $(date +%s) + ${MAXMIN:-150} * 60 )) > ~/r030_deadline
( s=$(( $(cat ~/r030_deadline) - $(date +%s) )); [ $s -gt 0 ] && sleep $s; selfdel ) > /dev/null 2>&1 < /dev/null &
echo $$ > ~/r030_job.pid
GUARD_NOTE="guard: self-delete at $(date -u -d @"$(cat ~/r030_deadline)" +%FT%TZ)"
if [ "$ATTEMPT" = 1 ]; then
  mkdir -p ~/r030_boot_"$(cat /proc/sys/kernel/random/boot_id)"       # this boot has its job: the resume script acts from the next boot on
  echo 1 > ~/r030_attempts
  for v in $GUARD_VARS; do printf 'export %s=%q\n' "$v" "${!v:-}"; done > ~/r030_job.env
  cat > ~/r030_resume.sh <<EOF
#!/usr/bin/env bash
# After a boot of the VM (crontab @reboot, or the launcher's watch): the job again from the top, once. The job arms
# the self-delete timer itself, from ~/r030_deadline. Prints RESUMED or NOT_RESUMED and the reason.
export HOME=$HOME USER=$USER PATH=$HOME/.local/bin:$(dirname "$GCLOUD"):/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd \$HOME
[ -e r030_done ] && { echo "NOT_RESUMED: the job is done"; exit 0; }
mkdir r030_boot_"\$(cat /proc/sys/kernel/random/boot_id)" 2>/dev/null || { echo "NOT_RESUMED: this boot already has its job"; exit 0; }
n=\$(cat r030_attempts 2>/dev/null || echo 1)
for i in \$(seq 1 60); do curl -s -m 5 -o /dev/null https://storage.googleapis.com && break; sleep 5; done      # the network after a boot
if [ \$n -ge 2 ] || [ \$(date +%s) -ge \$(cat r030_deadline) ]; then
  echo "NOT_RESUMED: attempt \$n was the last one, or the deadline has passed; deleting the VM"
  $GCLOUD compute tpus tpu-vm delete $NAME --zone $ZONE --quiet > /dev/null 2>&1; exit 0; fi
echo \$((n + 1)) > r030_attempts
. ./r030_job.env
ATTEMPT=\$((n + 1)) setsid nohup bash $GUARD_JOB > job_\$((n + 1)).log 2>&1 < /dev/null &
echo "RESUMED: attempt \$((n + 1)) at \$(date -u +%FT%TZ)"
EOF
  if ( crontab -l 2>/dev/null | grep -v r030_resume; echo "@reboot /bin/bash $HOME/r030_resume.sh > $HOME/r030_resume.log 2>&1" ) | crontab - 2>/dev/null; then
    GUARD_NOTE="$GUARD_NOTE; after a reboot the job starts again once (crontab; cron daemon $(pgrep -x cron > /dev/null 2>&1 && echo running || echo NOT RUNNING))"
  else
    GUARD_NOTE="$GUARD_NOTE; WARNING: no crontab on this VM, so after a reboot only the launcher's watch starts the job again"
  fi
else
  GUARD_NOTE="$GUARD_NOTE; RESTARTED after a reboot: attempt $ATTEMPT, the VM up since $(uptime -s 2>/dev/null)"
fi
