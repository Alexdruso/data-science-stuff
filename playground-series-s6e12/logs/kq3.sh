#!/bin/bash
# Watch kernels, push the queue as GPU sessions free, download finished outputs.
source /home/alexdruso/Desktop/data-science-stuff/.venv/bin/activate
cd /home/alexdruso/Desktop/data-science-stuff/playground-series-s6e12
queue=(s6e12-desc-full s6e12-asc-full)
watch=(s6e12-pilot-a s6e12-pilot-c)
declare -A last done_
while true; do
  for k in "${watch[@]}"; do
    [ -n "${done_[$k]}" ] && continue
    st=$(kaggle kernels status alessandrosanvito/$k 2>&1 | grep -o 'KernelWorkerStatus\.[A-Z_]*')
    [ "$st" != "${last[$k]}" ] && echo "$(date +%H:%M) $k $st" && last[$k]=$st
    if [[ "$st" == *COMPLETE* || "$st" == *ERROR* || "$st" == *CANCEL* ]]; then
      done_[$k]=1; mkdir -p kaggle_out/$k && kaggle kernels output alessandrosanvito/$k -p kaggle_out/$k >/dev/null 2>&1
      echo "$(date +%H:%M) downloaded $k"; grep -h "val auc\|Error\|Traceback" kaggle_out/$k/job*.log 2>/dev/null
    fi
  done
  if [ ${#queue[@]} -gt 0 ] && kaggle kernels push -p kaggle_kernels/${queue[0]} --accelerator NvidiaTeslaP100 2>&1 | grep -q "successfully pushed"; then
    echo "$(date +%H:%M) pushed ${queue[0]}"; watch+=("${queue[0]}"); queue=("${queue[@]:1}")
  fi
  [ ${#queue[@]} -eq 0 ] && [ ${#done_[@]} -eq ${#watch[@]} ] && break
  sleep 120
done
echo KQ_DONE
