#!/usr/bin/env bash
set -euo pipefail
export PYTHONPATH="$PWD/artifacts/reposed-wheel:$PWD/artifacts/rs-build/install:$PWD/artifacts/rs-roma-pkg:$PWD/scripts/registration"
export LD_LIBRARY_PATH="$PWD/artifacts/rs-build/sysroot/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
stage=$1
shift
peer=ycy/auto-research/strong-baselines-v1
transport='ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes'
ssh_peer=(ssh -F /home/agiuser/.ssh/ssh-peer-edge-04.conf -o BatchMode=yes Edge-04)
for seq in "$@"; do
    folder=outputs/openloris-rs/office1-$seq
    case "$stage" in
        prepare)
            until [[ -s data/openloris/office1-1_7-package.tar ]] && .venv/bin/python -c 'import json; assert "office1-1_7-package.tar" in json.load(open("data/openloris/manifest.json"))' 2>/dev/null; do sleep 10; done
            for action in extract prepare; do
                .venv/bin/python scripts/registration/recent/openloris_office.py "$action" --sequence "$seq"
            done
            ;;
        match)
            until "${ssh_peer[@]}" "test -s '$peer/$folder/files.txt' && test -s '$peer/data/openloris-color/office1-$seq/verified.json'"; do sleep 10; done
            mkdir -p "$folder" outputs/openloris-peer-color
            for f in selection.json files.txt; do rsync -aR -e "$transport" "Edge-04:$peer/./$folder/$f" .; done
            rsync -a -e "$transport" --files-from="$folder/files.txt" "Edge-04:$peer/data/openloris-color/" outputs/openloris-peer-color/
            (
                exec 9>outputs/5090-experiments.lock
                flock 9
                artifacts/modern-env/bin/python scripts/registration/recent/openloris_match.py --sequence "$seq"
            )
            ;&
        transfer)
            until [[ -s "$folder/match.complete" ]]; do sleep 5; done
            sha256sum "$folder"/*.npz "$folder/match-config.json" > "$folder/match.sha256"
            rsync -aR -e "$transport" "$folder"/*.npz "$folder/match-config.json" "$folder/match.sha256" "Edge-04:$peer/"
            "${ssh_peer[@]}" "cd '$peer' && sha256sum --quiet -c '$folder/match.sha256'"
            rsync -aR -e "$transport" "$folder/match.complete" "Edge-04:$peer/"
            if [[ $stage == match ]]; then
                while IFS= read -r name; do
                    [[ $name =~ ^office1-[1-7]/color/[0-9]+\.[0-9]+\.png$ && $name == office1-"$seq"/* ]]
                    rm -f -- "outputs/openloris-peer-color/$name"
                done < "$folder/files.txt"
            fi
            ;;
        solve)
            until [[ -s "$folder/match.complete" ]]; do sleep 5; done
            if [[ $seq == 1 ]]; then .venv/bin/python scripts/registration/recent/openloris_pose.py --sequence 1 --smoke; fi
            .venv/bin/python scripts/registration/recent/openloris_pose.py --sequence "$seq"
            ;;
        *) exit 2 ;;
    esac
done
