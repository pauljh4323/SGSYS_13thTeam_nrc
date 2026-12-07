#!/bin/bash
# Parallel range download (Zenodo limits each connection to ~0.35 MB/s): N chunks per file with curl -r, each
# resumable and retried; then concatenate and check the md5 published by the Zenodo API.
set -u
cd "$(dirname "$0")/../.."
N=16
pget() { # dir name url size md5
  local d=$1 n=$2 u=$3 size=$4 m=$5 cd="$1/.chunks_$2" step i s e
  if [ -f "$d/$n" ] && [ "$(md5sum "$d/$n" | cut -d' ' -f1)" = "$m" ]; then echo "OK (present) $n"; return 0; fi
  mkdir -p "$cd"; step=$(( (size + N - 1) / N ))
  for i in $(seq 0 $((N-1))); do
    s=$((i*step)); e=$(( s + step - 1 )); [ $e -ge $size ] && e=$((size-1))
    ( want=$((e-s+1)); f="$cd/part$(printf %02d $i)"
      for try in $(seq 1 30); do
        have=$( [ -f "$f" ] && stat -c %s "$f" || echo 0 )
        [ "$have" -ge "$want" ] && break
        curl -L -sS --max-time 3600 -r $((s+have))-$e "$u" >> "$f" || sleep 10
      done ) &
  done
  wait
  cat "$cd"/part* > "$d/$n"
  local got; got=$(md5sum "$d/$n" | cut -d' ' -f1)
  if [ "$got" = "$m" ]; then rm -rf "$cd"; echo "OK $n $got"; else echo "MD5 MISMATCH $n $got != $m"; return 1; fi
}
Z=https://zenodo.org/api/records
pget data_ext/dl_us8k UrbanSound8K.tar.gz $Z/1203745/files/UrbanSound8K.tar.gz/content 6023741708 9aa69802bbf37fb986f71ec1483a196e
pget data_ext/dl_fsd50k FSD50K.eval_audio.z01 $Z/4060432/files/FSD50K.eval_audio.z01/content 3221225472 3090670eaeecc013ca1ff84fe4442aeb
pget data_ext/dl_fsd50k FSD50K.eval_audio.zip $Z/4060432/files/FSD50K.eval_audio.zip/content 3037675767 6fa47636c3a3ad5c7dfeba99f2637982
echo DONE
