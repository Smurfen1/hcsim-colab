#!/usr/bin/env bash
# Använd bash pilot.sh PAKET SNAP06 NY_KATALOG A|B|C|D|E [--kor]
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$(realpath "$1")
ws=$(realpath "$2")
root=$(realpath -m "$3")
arm=$4
lr=5e-5
trainer=()
builder=()
case "$arm" in
 A) ;;
 B) trainer+=(--restore-value-fn) ;;
 C|D|E)
    lr=1e-5
    trainer+=(--restore-value-fn)
    if [[ $arm == D || $arm == E ]]; then builder+=(--motor); fi
    if [[ $arm == E ]]; then trainer+=(--p3-cost); fi ;;
 *) exit 2 ;;
esac
[[ ! -e "$root" ]] || { echo "Ange en ny katalog" >&2; exit 2; }
printf '%s  %s\n' 2fa7a8c1f8694d0312d55fc76785a90e1c041dd3b6cf942485bca6c49942133c "$ws" | sha256sum -c -
pkg="$root/paket"
cmd=(python3 -u "$pkg/kod/colab_trana_alt5847_art.py" Tyrannosaurus_rex 1310720 1024
 "--pkg-dir=$pkg" --spec=spec_alt6042_trex.json "--out-dir=$root/resultat" "--tag=alt6318_p3_$arm"
 "--ref-ga=$pkg/arter/Tyrannosaurus_rex/Tyrannosaurus_rex_ref_ga_130_alt6303_kandidat.npz"
 "--warmstart=$ws" --eval-ws --num-evals=9 --seed=6312 --impl=warp --naconmax=32768 --njmax=160
 "--lr=$lr" --ent=0.0005 --tvabent-glid-ledbroms --rak-v-mal=1.30 --alt6058-rak-andel=0.85
 --steg2-granser --knuff-prob=0.35 --knuff-min=0.40 --knuff-max=0.80
 --yaw-lar-kp=0.20 --yaw-lar-kd=0.03 --yaw-lar-cos=0.030
 --kake-marginal=0.012 --hals-lyft=-0.040 --trex-d58-motor --no-cbest "${trainer[@]}")
printf '%q ' "${cmd[@]}"
printf '\n'
if [[ ${5:-} == --kor ]]; then
    python3 "$here/bygg_p3.py" "$src" "$pkg" "${builder[@]}"
    "${cmd[@]}" | tee "$root/train.log"
    python3 "$here/grind.py" "$root"/resultat/*_eval.json
fi
