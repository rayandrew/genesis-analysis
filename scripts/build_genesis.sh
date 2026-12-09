#!/bin/bash
# Raw run -> compacted -> genesis file.
#
# Usage: build_genesis.sh RAW OUT APP SYSTEM INPUT NODES PPN
#   RAW   one folder per PAPI set (set1, set2, ...), each with the app traces
#         and the dftracer_service traces (service_*.pfw.gz) of that set
#   OUT   new folder; gets OUT/APP/SYSTEM/INPUT/nodes_N/ppn_M/compacted/ and
#         OUT/genesis.pfw.gz
#
# dftracer_split and dftracer_genesis_gen_dist come from PATH. The genesis step
# needs a dftracer-utils that reads all Variorum power families and names a PAPI
# set by its rocp_sdk counters too.
set -euo pipefail

if [ $# -ne 7 ]; then
  sed -n '4,8p' "$0" >&2
  exit 2
fi
raw=$1 out=$2 app=$3 system=$4 input=$5 nodes=$6 ppn=$7

leaf="$out/$app/$system/$input/nodes_$nodes/ppn_$ppn"
if [ -e "$leaf/compacted" ] || [ -e "$out/genesis.pfw.gz" ]; then
  echo "$out already holds a compacted run or a genesis file;" \
    "delete $leaf/compacted and $out/genesis.pfw.gz to rebuild" >&2
  exit 1
fi
stage="$leaf/.stage"
rm -rf "$stage"
mkdir -p "$stage"
trap 'rm -rf "$stage"' EXIT

shopt -s nullglob
for set_dir in "$raw"/*/; do
  set_name=$(basename "$set_dir")
  for f in "$set_dir"*.pfw.gz; do
    # Sets can hold traces with the same name, such as the service trace.
    b=$(basename "$f" .pfw.gz)
    cp "$f" "$stage/${b}__$set_name.pfw.gz"
  done
done

dftracer_split -o "$leaf/compacted" --app-name "$app" --chunk-size 4MB --compress --verify "$stage"
dftracer_genesis_gen_dist -o "$out/genesis.pfw.gz" "$out/$app"
# gen_dist exits 0 when it skips every run, and then the file is empty.
if [ ! -s "$out/genesis.pfw.gz" ]; then
  echo "no run was written to $out/genesis.pfw.gz" >&2
  exit 1
fi
