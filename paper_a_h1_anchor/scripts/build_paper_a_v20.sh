#!/usr/bin/env bash
set -euo pipefail

paper_dir=$(cd "$(dirname "$0")/.." && pwd)
build_dir=${1:-$(mktemp -d /tmp/papera-v24-build.XXXXXX)}
mkdir -p "$build_dir"
build_dir=$(cd "$build_dir" && pwd)
export SOURCE_DATE_EPOCH=${SOURCE_DATE_EPOCH:-1796688000}

cd "$paper_dir"
python3 scripts/sync_paper_a_v20_typeset.py
cd exports

build_tex() {
    local name=$1
    for pass in 1 2 3; do
        if ! pdflatex -halt-on-error -interaction=nonstopmode -output-directory="$build_dir" "$name.tex" >"$build_dir/$name.pass$pass.log"; then
            tail -60 "$build_dir/$name.pass$pass.log"
            return 1
        fi
    done
}
build_tex PaperA_NatureComms &
main_pid=$!
build_tex PaperA_Supplementary_Information &
si_pid=$!
pandoc --fail-if-warnings --from=markdown PaperA_Manuscript_Source.md -o "$build_dir/unstyled.docx"
cp "$build_dir/unstyled.docx" "$build_dir/PaperA_Manuscript_Submission.docx"
python3 style_docx.py "$build_dir/PaperA_Manuscript_Submission.docx"
wait "$main_pid"
wait "$si_pid"

for mapping in 'PaperA_NatureComms.pdf PaperA_NatureComms_Typeset.pdf' \
    'PaperA_Supplementary_Information.pdf PaperA_Supplementary_Information.pdf' \
    'PaperA_Manuscript_Submission.docx PaperA_Manuscript_Submission.docx'; do
    read -r source target <<<"$mapping"
    cp "$build_dir/$source" "$target"
    cp "$build_dir/$source" "${target%.*}_v24.${target##*.}"
done
printf '%s\n' "$build_dir"
