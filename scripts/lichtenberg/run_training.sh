#!/bin/bash
#SBATCH -J base_scenario_ctown
#SBATCH --nodes=1
#SBATCH --tasks-per-node=96
#SBATCH --ntasks=96
#SBATCH --exclusive
#SBATCH -c 1
#SBATCH --mem-per-cpu=3800
#SBATCH --gres=gpu
#SBATCH -t 24:00:00
#SBATCH -A project02473
#SBATCH -e /work/scratch/di91cure/logs/test.err.%j
#SBATCH -o /work/scratch/di91cure/logs/test.out.%j
#SBATCH --mail-user=daniele.inturri@stud.tu-darmstadt.de
#SBATCH --mail-type=ALL
# -------------------------------

cd /home/di91cure/major-minor-wds
source .venv/bin/activate
export PYTHONPATH='.'

# Getting the node names
nodes=$(scontrol show hostnames "$SLURM_JOB_NODELIST")
nodes_array=($nodes)

head_node=${nodes_array[0]}
head_node_ip=$(srun --nodes=1 --ntasks=1 -w "$head_node" hostname --ip-address)

# if we detect a space character in the head node IP, we'll
# convert it to an ipv4 address. This step is optional.
if [[ "$head_node_ip" == *" "* ]]; then
IFS=' ' read -ra ADDR <<<"$head_node_ip"
if [[ ${#ADDR[0]} -gt 16 ]]; then
  head_node_ip=${ADDR[1]}
else
  head_node_ip=${ADDR[0]}
fi
echo "IPV6 address detected. We split the IPV4 address as $head_node_ip"
fi

port=6379
ip_head=$head_node_ip:$port
export ip_head
echo "IP Head: $ip_head"

echo "Starting HEAD at $head_node"
srun --nodes=1 --ntasks=1 -w "$head_node" \
    ray start --head --node-ip-address="$head_node_ip" --port=$port --block &

sleep 20
ray status

# run script
python ./scripts/training/train_base_scenario_ctwon.py
