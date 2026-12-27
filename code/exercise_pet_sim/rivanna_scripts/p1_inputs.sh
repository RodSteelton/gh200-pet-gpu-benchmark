#!/bin/bash
# Paper 1, run IMG: make sure DEST holds the original Rivanna inputs with the right md5.
# Usage: bash p1_inputs.sh DEST [SOURCE_DIR ...]   Prints OK, COPIED or NEED per file.
DEST=$1; shift; SRC_LIST="$*"; mkdir -p $DEST
for pair in "events_fastmc_R280_slot_P90_10000000.npz 4d00a7cfa79f2513bc521a782eb4722b" "sens_R280_slot_P90_v3.npy def79a9f184b3f079a740b972102bc3d"; do
  set -- $pair; f=$1; m=$2
  have() { [ -e "$1" ] && [ "$(md5sum < "$1" | cut -c1-32)" = "$m" ]; }
  if have $DEST/$f; then echo "OK $f"; continue; fi
  for s in $SRC_LIST; do
    if have $s/$f; then cp $s/$f $DEST/$f && echo "COPIED $f from $s"; break; fi
  done
  have $DEST/$f || echo "NEED $f"
done
ls -l $DEST
