#!/usr/bin/env bash
set -euo pipefail
export LC_ALL=C

usage() {
    cat >&2 <<'EOF'
Usage from the lab directory:
  bash scripts/run.sh report SUBMISSION
  bash scripts/run.sh sanitize SUBMISSION CHECK_MLP
  bash scripts/run.sh systems BINARY NAME [INPUT]
  bash scripts/run.sh compute BINARY NAME [INPUT]
EOF
    exit 2
}

profile() {
    local tool=$1 binary=$2 name=$3 input=$4
    local output="build/profiles/$name"
    local args=(--mode train --input "$input" --output "$output.ckpt"
        --epochs 6 --batch-size 32)
    mkdir -p build/profiles

    if [[ $tool == systems ]]; then
        nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
            --cuda-event-trace=false --force-overwrite=true \
            --output="$output" "$binary" "${args[@]}"
        nsys stats --force-export=true \
            --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,cuda_api_sum,nvtx_pushpop_sum \
            "$output.nsys-rep" > "$output.txt"
    else
        ncu --kernel-name-base function \
            --kernel-name 'regex:^(MseForward|ReduceMse|MseBackward|SgdUpdate)$' \
            --launch-skip 8 --launch-count 8 \
            --section LaunchStats --section Occupancy --section SpeedOfLight \
            --force-overwrite --export "$output" "$binary" "${args[@]}"
        ncu --import "$output.ncu-rep" --page details > "$output.txt"
    fi
}

sanitize() {
    local binary=$1 checker=$2 output=build/sanitizer
    mkdir -p "$output"
    cp data/test_data.txt "$output/test_data.txt"
    compute-sanitizer --tool memcheck --error-exitcode 3 \
        "$binary" --mode train --input data/train_data.txt --epochs 2 \
        --output "$output/model.ckpt"
    compute-sanitizer --tool memcheck --error-exitcode 3 \
        "$binary" --input "$output/test_data.txt" --output "$output/predictions.txt"
    compute-sanitizer --tool racecheck --error-exitcode 3 "$checker" --reduce
    compute-sanitizer --tool synccheck --error-exitcode 3 "$checker" --reduce
}

make_points() {
    local count=$1 offset=$2
    awk -v n="$count" -v offset="$offset" 'BEGIN {
        pi = atan2(0, -1)
        for (i = 0; i < n; ++i) {
            x = -pi + 2*pi*(i + offset)/n
            printf "%.9f\n", x
        }
    }'
}

measure_mse() {
    paste "$1" "$2" | awk 'NF != 2 { bad = 1; exit }
        { error = sin($1) - $2; sum += error * error }
        END { if (bad || !NR) exit 1; printf "%.9g\n", sum/NR }'
}

report() {
    local binary=$1 work=build/report max_epochs=100 epoch_step=10
    local epochs best_epochs train_mse val_mse
    command -v gnuplot >/dev/null || { echo "Install gnuplot with pngcairo support" >&2; return 1; }
    mkdir -p "$work" results

    cp data/train_data.txt "$work/train.txt"
    cp data/test_data.txt "$work/test.txt"
    awk '{ print $1 }' "$work/train.txt" > "$work/train-x.txt"
    make_points 79 0.25 > "$work/val.txt"

    : > "$work/mse.tsv"
    for ((epochs = epoch_step; epochs <= max_epochs; epochs += epoch_step)); do
        "$binary" --mode train --input "$work/train.txt" --epochs "$epochs" \
            --output "$work/model.ckpt"
        "$binary" --input "$work/train-x.txt" --output "$work/train-predictions.txt"
        "$binary" --input "$work/val.txt" --output "$work/val-predictions.txt"
        train_mse=$(measure_mse "$work/train-x.txt" "$work/train-predictions.txt")
        val_mse=$(measure_mse "$work/val.txt" "$work/val-predictions.txt")
        printf '%d\t%s\t%s\n' "$epochs" "$train_mse" "$val_mse" >> "$work/mse.tsv"
    done

    best_epochs=$(awk 'NR == 1 || $3 < best_mse { best_mse = $3; best_epochs = $1 }
        END { print best_epochs }' "$work/mse.tsv")
    "$binary" --mode train --input "$work/train.txt" --epochs "$best_epochs" \
        --output "$work/model.ckpt"
    "$binary" --input "$work/test.txt" --output "$work/test-predictions.txt"
    paste "$work/test.txt" "$work/test-predictions.txt" > "$work/test.tsv"
    draw_plots "$best_epochs" "$max_epochs"
}

draw_plots() {
    gnuplot -e "epochs=$1; max_epochs=$2" - <<'EOF'
set terminal pngcairo size 1100,560 font ",13"
set grid back lc rgb "#d8dee8"
set border 3
set tics nomirror
set output "results/test-predictions.png"
set title sprintf("Test predictions after %d epochs", epochs)
set xlabel "x (rad)"
set ylabel "y"
set xrange [-pi:pi]
set key top left
plot sin(x) with lines lw 2 dt 2 lc rgb "#536578" title "sin(x)", \
    "build/report/test.tsv" using 1:2 with lines lw 2 lc rgb "#006bb0" title "MLP prediction"
set output "results/learning-curve.png"
set title "Training and validation error"
set xlabel "Epochs"
set ylabel "MSE"
set xrange [0:max_epochs]
set logscale y
set key top right
plot "build/report/mse.tsv" using 1:2 with linespoints lw 2 pt 7 lc rgb "#006bb0" title "Train", \
     "" using 1:3 with linespoints lw 2 pt 5 lc rgb "#bc4c05" title "Validation"
EOF
}

case "${1:-}" in
    report)
        [[ $# == 2 ]] || usage
        report "$2"
        ;;
    sanitize)
        [[ $# == 3 ]] || usage
        sanitize "$2" "$3"
        ;;
    systems|compute)
        [[ $# == 3 || $# == 4 ]] || usage
        profile "$1" "$2" "$3" "${4:-data/profile_train.txt}"
        ;;
    *) usage ;;
esac
