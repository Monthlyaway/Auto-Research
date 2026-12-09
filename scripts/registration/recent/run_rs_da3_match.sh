#!/usr/bin/env bash
set -euo pipefail
peer=ycy/auto-research/strong-baselines-v1
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
export PYTHONPATH="$PWD/artifacts/da3-deps:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
family=${RSVI_FRONTEND:-da3}
case "$family" in
    da3) matcher=romav2; script=rsvi_da3_extract.py ;;
    patch2pix) matcher=loma; script=rsvi_patch2pix.py ;;
    *) exit 2 ;;
esac
p=artifacts/modern-env/bin/python
stage=outputs/rsvi-"$family"-staged
mkdir -p "$stage"
cp data/tum-rsvi/calibration.yaml "$stage/"
for seq in "$@"; do
    folder=dataset-seq$seq
    root=data/tum-rsvi
    if [[ $seq -gt 2 ]]; then
        root=$stage
        for f in manifest.json publisher-md5.txt dso/camchain.yaml mav0/cam1/data.csv mav0/mocap0/data.csv; do
            echo "$folder/$f"
        done > "$stage/$folder.sources"
        rsync -a -e "$transport" --files-from="$stage/$folder.sources" "Edge-04:$peer/data/tum-rsvi/" "$stage/"
        for gap in 10 20; do
            cache="outputs/rsvi-$matcher/seq$seq/cam1/stride$gap/acs.h5"
            until ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes Edge-04 "cd '$peer' && .venv/bin/python -c 'import h5py; assert h5py.File(\"$cache\").attrs[\"complete\"]'" 2>/dev/null; do sleep 8; done
            rsync -aR -e "$transport" "Edge-04:$peer/./$cache" .
        done
        "$p" - "$seq" "$stage/$folder.images" "$matcher" <<'PY'
import h5py,json,sys
from pathlib import Path
seq=int(sys.argv[1])
names=set()
for gap in (10,20):
    with h5py.File(f"outputs/rsvi-{sys.argv[3]}/seq{seq}/cam1/stride{gap}/acs.h5") as h:
        assert h.attrs["complete"]
        for pair in json.loads(h.attrs["config"])["pairs"]:
            for point in pair:
                tag, ts = point.split("_")
                assert tag == f"seq{seq}" and ts.isdecimal()
                names.add(f"dataset-seq{seq}/mav0/cam1/data/{ts}.png")
Path(sys.argv[2]).write_text("".join(s+"\n" for s in sorted(names)))
PY
        rsync -a -e "$transport" --files-from="$stage/$folder.images" "Edge-04:$peer/data/tum-rsvi/" "$stage/"
    fi
    (
        exec 9>outputs/5090-experiments.lock
        flock 9
        app=("$p" "scripts/registration/recent/$script" --data "$root" --sequence "$seq")
        if [[ $seq == 1 ]]; then "${app[@]}" --smoke; fi
        "${app[@]}"
    )
    for gap in 10 20; do
        d="outputs/rsvi-$family/seq$seq/cam1/stride$gap"
        test -s "$d/complete"
        sha256sum "$d"/*.npz "$d/config.json" > "$d/manifest.sha256"
        rsync -aR -e "$transport" --exclude=complete "$d/" "Edge-04:$peer/"
        ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes Edge-04 "cd '$peer' && sha256sum --quiet -c '$d/manifest.sha256'"
        rsync -aR -e "$transport" "$d/complete" "Edge-04:$peer/"
    done
    if [[ $seq -gt 2 ]]; then
        while IFS= read -r image; do
            [[ $image =~ ^dataset-seq[0-9]+/mav0/cam1/data/[0-9]+\.png$ && $image == "$folder/"* ]]
            rm -f -- "$stage/$image"
        done < "$stage/$folder.images"
    fi
done
