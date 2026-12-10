#!/usr/bin/env bash
# Showcase outputs of the AI musician + symphony mode -> output/final_demo_ai/ (see docs/MUSIC_AI.md).
set -u
cd "$(dirname "$0")/.."
export OMR_PAGE_TRACK_EXTENT=${OMR_PAGE_TRACK_EXTENT:-0} OMR_FERMATA_SIDE=${OMR_FERMATA_SIDE:-0}
PY=${PY:-python}
export PYTHONIOENCODING=utf-8
OUT=output/final_demo_ai
mkdir -p $OUT
DET="--detector runs/yolo_dyn_v1/weights/best.pt --lm data/lm_semantic_v2.json"
S=assets/examples/symphony

echo "[1] two-movement condensed symphony (photo pages of a 12-instrument full score), cinematic performance"
$PY -m omr.inference.full --movement $S/mvtI_p1.png $S/mvtI_p2.png $S/mvtI_p3.png $S/mvtI_p4.png $S/mvtI_p5.png $S/mvtI_p6.png \
    --movement $S/mvtII_p1.png $S/mvtII_p2.png $S/mvtII_p3.png $S/mvtII_p4.png $S/mvtII_p5.png $S/mvtII_p6.png \
    --movement-names "I. Allegro" "II. Menuetto" --out $OUT/symphony $DET --style cinematic --reduction --minus-one \
    > $OUT/symphony.log 2>&1

echo "[2] Bach chorale photographed on a desk, described in words"
$PY -m omr.inference.full --image assets/examples/bach_bwv66_6_desk_photo.jpg --out $OUT/bach_photo $DET \
    --perform "solemn and singing, broad final ritardando, in a big church" > $OUT/bach_photo.log 2>&1

echo "[3] one PRIMUS staff -> embellished melody with a piano accompaniment, classical style"
$PY -m omr.inference.full --image assets/examples/primus_000114786.png --out $OUT/primus_arranged $DET \
    --style classical --embellish 0.6 --harmonize piano > $OUT/primus_arranged.log 2>&1

echo "[4] same staff, jazz trio (walking bass + comping) with swing"
$PY -m omr.inference.full --image assets/examples/primus_000114786.png --out $OUT/primus_jazz $DET \
    --style jazz --embellish 0.5 --embellish-style jazz --harmonize jazz > $OUT/primus_jazz.log 2>&1

echo "[5] orchestra page: romantic performance, practice tracks, piano reduction, clarinet part for alto sax"
$PY -m omr.inference.full --image assets/examples/orchestra6_page.png --out $OUT/orch6_page $DET \
    --style romantic --minus-one --reduction --transpose-part 3:"alto saxophone" > $OUT/orch6_page.log 2>&1

echo "[6] digital score (music21 corpus, Haydn string quartet op. 74/1, 1st movement, 40 bars): studio"
$PY -m omr.music.studio corpus:haydn/opus74no1/movement1 --max-measures 40 --out $OUT/haydn_op74 --style classical \
    --reduction --minus-one --transpose-part 1:clarinet > $OUT/haydn_op74.log 2>&1

echo "[7] learn a personal style: a 'recorded' expressive performance of BWV 66.6 is learned and applied to another chorale"
$PY - <<'EOF' > $OUT/learn_style.log 2>&1
from dataclasses import replace
from omr.music.convert import score_from_corpus
from omr.music.performance import STYLES, perform
from omr.music.timeline import build_timeline, write_performance_midi
tl = build_timeline(score_from_corpus("bach/bwv66.6"))
me = replace(STYLES["romantic"], name="my playing", phrase_rubato=0.09, final_ritard=0.5, melody_lead=14, seed=7)
write_performance_midi(tl, perform(tl, me), "output/final_demo_ai/my_performance_bwv66.mid")
print("wrote output/final_demo_ai/my_performance_bwv66.mid")
EOF
$PY -m omr.music.studio corpus:bach/bwv66.6 --out $OUT/learned_bwv66 --learn-style $OUT/my_performance_bwv66.mid >> $OUT/learn_style.log 2>&1
cp $OUT/learned_bwv66_profile.json $OUT/my_profile.json
$PY -m omr.music.studio corpus:bach/bwv40.8 --out $OUT/my_style_bwv40 --style $OUT/my_profile.json >> $OUT/learn_style.log 2>&1
echo AI_DEMOS_DONE
